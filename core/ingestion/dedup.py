"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Cross-provider activity deduplication (Garmin <-> Strava, API <-> Archive).

Matches identical workouts even when providers assign different `activityId`s,
use slightly different sport labels (e.g. `running` vs `TrailRun`), recalculate
GPS distance/moving time slightly differently, or store Strava fake-Z local
timestamps alongside FIT real-UTC timestamps.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

# Sport family mapping so Garmin & Strava labels for the same workout align.
_SPORT_FAMILY_MAP: Dict[str, str] = {
    "RUN": "foot",
    "RUNNING": "foot",
    "TRAILRUN": "foot",
    "TRAILRUNNING": "foot",
    "VIRTUALRUN": "foot",
    "TREADMILLRUNNING": "foot",
    "HIKE": "foot",
    "HIKING": "foot",
    "WALK": "foot",
    "WALKING": "foot",
    "RIDE": "bike",
    "BIKE": "bike",
    "CYCLING": "bike",
    "ROADBIKING": "bike",
    "MOUNTAINBIKING": "bike",
    "GRAVELRIDE": "bike",
    "VIRTUALRIDE": "bike",
    "EBIKERIDE": "bike",
    "INDOORCYCLING": "bike",
    "BACKCOUNTRYSKI": "ski",
    "BACKCOUNTRYSKIING": "ski",
    "ALPINESKI": "ski",
    "ALPINESKIING": "ski",
    "NORDICSKI": "ski",
    "CROSSCOUNTRYSKIING": "ski",
    "RESORTSKIING": "ski",
    "SNOWBOARD": "ski",
    "SWIM": "swim",
    "SWIMMING": "swim",
    "LAPSWIMMING": "swim",
    "OPENWATERSWIMMING": "swim",
    "ROCKCLIMBING": "climb",
    "INDOORCLIMBING": "climb",
    "BOULDERING": "climb",
}

SAME_START_TOLERANCE_SEC = 20.0  # one watch recording: no second workout can start this close
DIRECT_TIME_TOLERANCE_SEC = 180.0  # 3 min (clock skew / privacy-zone trim)
TZ_SHIFT_TOLERANCE_SEC = 60.0  # exact local-vs-UTC offset (<= 1 min drift)
TZ_SHIFT_MAX_SEC = 14 * 3600.0
TZ_SHIFT_STEP_SEC = 3600.0  # whole-hour timezone offsets


def canonical_sport_family(sport: Any) -> str:
    """Normalize provider sport labels to a cross-provider canonical family."""
    if sport is None:
        return ""
    raw = str(sport).strip()
    if not raw or raw.lower() == "nan":
        return ""
    compact = "".join(ch for ch in raw.upper() if ch.isalnum())
    return _SPORT_FAMILY_MAP.get(compact, compact)


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _parse_epoch_seconds(value: Any) -> Optional[float]:
    """Parse ISO / datetime / epoch timestamp to POSIX seconds (naive treated as UTC)."""
    if value is None or value == "":
        return None
    if isinstance(value, dt.datetime):
        parsed = value
    elif isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        parsed = value.to_pydatetime()
    elif isinstance(value, (int, float)) and math.isfinite(float(value)):
        ts = float(value)
        if abs(ts) > 100_000_000_000_000:
            ts /= 1_000_000.0
        elif abs(ts) > 100_000_000_000:
            ts /= 1_000.0
        return ts
    else:
        raw = str(value).strip()
        if not raw or raw.lower() in {"nan", "nat", "none"}:
            return None
        try:
            parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            ts_pd = pd.to_datetime(raw, errors="coerce", format="mixed", utc=True)
            if pd.isna(ts_pd):
                return None
            return float(ts_pd.timestamp())
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return float(parsed.astimezone(dt.timezone.utc).timestamp())


def _is_near_tz_offset(abs_diff_sec: float) -> bool:
    """True when abs_diff_sec is within 60 s of an exact whole-hour timezone offset."""
    if abs_diff_sec <= DIRECT_TIME_TOLERANCE_SEC or abs_diff_sec > TZ_SHIFT_MAX_SEC + TZ_SHIFT_TOLERANCE_SEC:
        return False
    nearest_step = round(abs_diff_sec / TZ_SHIFT_STEP_SEC) * TZ_SHIFT_STEP_SEC
    if nearest_step < TZ_SHIFT_STEP_SEC:
        return False
    return abs(abs_diff_sec - nearest_step) <= TZ_SHIFT_TOLERANCE_SEC


@dataclass(frozen=True)
class _ActivitySignature:
    activity_id: str
    athlete_id: str
    source: str
    sport_family: str
    epoch_sec: Optional[float]
    distance_km: Optional[float]
    elapsed_sec: Optional[float]
    moving_sec: Optional[float]


def _signature_from_row(row: Mapping[str, Any]) -> Optional[_ActivitySignature]:
    aid = str(row.get("activityId") or "").strip()
    if not aid or aid.lower() == "nan":
        return None
    athlete_id = str(row.get("athleteId") or "").strip()
    source = str(row.get("source") or "").strip().lower()
    return _ActivitySignature(
        activity_id=aid,
        athlete_id=athlete_id,
        source=source,
        sport_family=canonical_sport_family(row.get("sportType")),
        epoch_sec=_parse_epoch_seconds(row.get("startTime")),
        distance_km=_to_float(row.get("distanceKm")),
        elapsed_sec=_to_float(row.get("elapsedSec")),
        moving_sec=_to_float(row.get("movingSec")),
    )


def _sports_compatible(fam_a: str, fam_b: str) -> bool:
    if not fam_a or not fam_b:
        return True
    return fam_a == fam_b


def _distance_compatible(
    dist_a: Optional[float],
    dist_b: Optional[float],
    *,
    strict: bool,
) -> Optional[bool]:
    """Compare two distances in km. Returns None if at least one is missing/zero."""
    if dist_a is None or dist_b is None:
        return None
    if dist_a <= 0.1 and dist_b <= 0.1:
        return None
    if dist_a <= 0.1 or dist_b <= 0.1:
        # One activity has real GPS distance (> 100 m) and the other has ~0 -> not the same
        return max(dist_a, dist_b) <= 0.35
    abs_tol = 0.20 if strict else 0.35
    rel_tol = 0.05 if strict else 0.08
    return abs(dist_a - dist_b) <= max(abs_tol, rel_tol * max(dist_a, dist_b))


def _duration_compatible(
    elapsed_a: Optional[float],
    moving_a: Optional[float],
    elapsed_b: Optional[float],
    moving_b: Optional[float],
    *,
    strict: bool,
) -> Optional[bool]:
    """Compare durations (checking elapsed-vs-elapsed and moving-vs-moving pairs)."""
    pairs: List[Tuple[float, float]] = []
    if elapsed_a and elapsed_a > 0 and elapsed_b and elapsed_b > 0:
        pairs.append((elapsed_a, elapsed_b))
    if moving_a and moving_a > 0 and moving_b and moving_b > 0:
        pairs.append((moving_a, moving_b))
    if not pairs:
        # Cross fallback (e.g. one provider only populated elapsed or moving)
        dur_a = elapsed_a or moving_a
        dur_b = elapsed_b or moving_b
        if dur_a and dur_a > 0 and dur_b and dur_b > 0:
            pairs.append((dur_a, dur_b))
    if not pairs:
        return None
    abs_tol = 90.0 if strict else 120.0
    rel_tol = 0.08 if strict else 0.12
    return any(abs(a - b) <= max(abs_tol, rel_tol * max(a, b)) for a, b in pairs)


def _match_score(
    existing: _ActivitySignature,
    *,
    athlete_id: str,
    incoming_source: str,
    sport_family: str,
    candidate_epochs: Sequence[float],
    distance_km: Optional[float],
    elapsed_sec: Optional[float],
    moving_sec: Optional[float],
) -> Optional[float]:
    """Return match distance (lower is better) if existing is the same workout, else None."""
    if existing.athlete_id and athlete_id and existing.athlete_id != athlete_id:
        return None
    # Same-provider activities have authoritative IDs; fuzzy dedup only applies cross-provider
    if existing.source and incoming_source and existing.source == incoming_source:
        return None
    if existing.epoch_sec is None or not candidate_epochs:
        return None
    if not _sports_compatible(existing.sport_family, sport_family):
        return None

    best_direct = min(abs(existing.epoch_sec - ep) for ep in candidate_epochs)
    if best_direct <= DIRECT_TIME_TOLERANCE_SEC:
        dist_ok = _distance_compatible(existing.distance_km, distance_km, strict=False)
        dur_ok = _duration_compatible(
            existing.elapsed_sec, existing.moving_sec, elapsed_sec, moving_sec, strict=False
        )
        # Providers count pauses and ski lifts differently, so one of distance or duration may disagree
        if best_direct <= SAME_START_TOLERANCE_SEC and (dist_ok or dur_ok):
            return best_direct
        if dist_ok is False or dur_ok is False:
            return None
        # Require at least one positive metric confirmation (or both missing -> exact same timestamp <= 60 s)
        if dist_ok is None and dur_ok is None and best_direct > 60.0:
            return None
        return best_direct

    # Timezone-shift fallback (e.g. Strava fake-Z local time vs Garmin FIT real UTC):
    # require strict agreement on BOTH distance (> 0.1 km) AND duration.
    tz_diffs = [
        diff
        for ep in candidate_epochs
        if _is_near_tz_offset(diff := abs(existing.epoch_sec - ep))
    ]
    if not tz_diffs:
        return None
    dist_ok = _distance_compatible(existing.distance_km, distance_km, strict=True)
    dur_ok = _duration_compatible(
        existing.elapsed_sec, existing.moving_sec, elapsed_sec, moving_sec, strict=True
    )
    if dist_ok is True and dur_ok is True:
        # Penalize tz-shifted matches above direct matches so direct always wins
        return 1000.0 + min(tz_diffs)
    return None


class ActivityMatchIndex:
    """In-memory index for fast O(N) exact & cross-provider activity deduplication."""

    def __init__(self, activities_df: Optional[pd.DataFrame] = None) -> None:
        self._by_id: Dict[str, _ActivitySignature] = {}
        self._items: List[_ActivitySignature] = []
        if activities_df is not None and not activities_df.empty:
            for row in activities_df.to_dict(orient="records"):
                self.add(row)

    def add(self, row: Mapping[str, Any]) -> None:
        sig = _signature_from_row(row)
        if sig is None:
            return
        if sig.activity_id in self._by_id:
            self._items = [it for it in self._items if it.activity_id != sig.activity_id]
        self._by_id[sig.activity_id] = sig
        self._items.append(sig)

    def has_id(self, activity_id: str) -> bool:
        return str(activity_id) in self._by_id

    def find_duplicate(
        self,
        incoming: Mapping[str, Any],
        *,
        extra_start_times: Sequence[Any] = (),
    ) -> Optional[str]:
        """Return existing canonical activityId if `incoming` matches an existing workout."""
        incoming_id = str(incoming.get("activityId") or "").strip()
        if incoming_id and incoming_id in self._by_id:
            return incoming_id

        athlete_id = str(incoming.get("athleteId") or "").strip()
        incoming_source = str(incoming.get("source") or "").strip().lower()
        sport_family = canonical_sport_family(incoming.get("sportType"))
        distance_km = _to_float(incoming.get("distanceKm"))
        elapsed_sec = _to_float(incoming.get("elapsedSec"))
        moving_sec = _to_float(incoming.get("movingSec"))

        candidate_epochs: List[float] = []
        for raw_ts in (incoming.get("startTime"), *extra_start_times):
            ep = _parse_epoch_seconds(raw_ts)
            if ep is not None and ep not in candidate_epochs:
                candidate_epochs.append(ep)
        if not candidate_epochs:
            return None

        best_id: Optional[str] = None
        best_score: Optional[float] = None
        for existing in self._items:
            score = _match_score(
                existing,
                athlete_id=athlete_id,
                incoming_source=incoming_source,
                sport_family=sport_family,
                candidate_epochs=candidate_epochs,
                distance_km=distance_km,
                elapsed_sec=elapsed_sec,
                moving_sec=moving_sec,
            )
            if score is not None and (best_score is None or score < best_score):
                best_score = score
                best_id = existing.activity_id
        return best_id


def overlaps_other_provider(incoming: Mapping[str, Any], activities_df: pd.DataFrame) -> bool:
    """True when another provider already has an activity recorded at the same local time.

    Broader than `find_duplicate`: also catches the legs of a multisport activity.
    """
    start = _parse_epoch_seconds(incoming.get("startTime"))
    if start is None or activities_df.empty:
        return False
    end = start + (_to_float(incoming.get("elapsedSec")) or 0.0)
    source = str(incoming.get("source") or "").strip().lower()
    for row in activities_df[["source", "startTime", "elapsedSec"]].to_dict("records"):
        other = _parse_epoch_seconds(row["startTime"])
        if other is None or str(row["source"] or "").strip().lower() == source:
            continue
        if start < other + (_to_float(row["elapsedSec"]) or 0.0) and other < end:
            return True
    return False


def find_duplicate_pairs(activities_df: pd.DataFrame) -> List[Tuple[str, str]]:
    """Scan an activities DataFrame and return likely duplicate `(id_a, id_b)` pairs."""
    if activities_df is None or activities_df.empty:
        return []
    seen = ActivityMatchIndex()
    pairs: List[Tuple[str, str]] = []
    for row in activities_df.to_dict(orient="records"):
        aid = str(row.get("activityId") or "").strip()
        if not aid:
            continue
        match = seen.find_duplicate(row)
        if match is not None and match != aid:
            pairs.append((match, aid))
        else:
            seen.add(row)
    return pairs
