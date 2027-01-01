"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

ClimbsService: persistence, caching, ranking, and exclusion management
for the pluggable Climbs & Descents module.

Storage:
- Segmented climbs/descents cached in the `climbs` Parquet dataset
  (per-activity rows via api.store.read/write_activity_dataset).
- User exclusions persisted in `climb_exclusions.csv` (DuckDB table
  `climb_exclusions`) keyed by `activityId:segmentId`.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any, Callable, Dict, Optional, Sequence, Set, Tuple

import pandas as pd

from core.sports import normalize_sport_type, resolve_series_sports
from modules.climbs.segmentation import (
    CLIMB_SPORTS,
    SEGMENT_COLUMNS,
    VMA_GROUPS,
    estimate_uphill_vma,
    segment_climbs_and_descents,
    vma_group_for_sport,
    vma_group_sports,
)

LOGGER = logging.getLogger(__name__)

EXCLUSIONS_FILE = "climb_exclusions.csv"
EXCLUSION_COLUMNS = ("exclusionKey", "athleteId", "activityId", "segmentId", "reason", "updatedAt")
CLIMBS_DATASET = "climbs"


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class ClimbsService:
    """Service layer for climb/descent segmentation, caching, ranking, and exclusions."""

    def __init__(self, api: Any) -> None:
        self.api = api
        self.store = api.store

    # ------------------------------------------------------------------
    # Exclusions (climb_exclusions.csv)
    # ------------------------------------------------------------------
    def _read_exclusions(self) -> pd.DataFrame:
        df = self.store.read_csv(EXCLUSIONS_FILE)
        if df.empty:
            return pd.DataFrame(columns=list(EXCLUSION_COLUMNS))
        for col in EXCLUSION_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df

    def _write_exclusions(self, df: pd.DataFrame) -> None:
        out = df.copy()
        for col in EXCLUSION_COLUMNS:
            if col not in out.columns:
                out[col] = ""
        self.store.write_csv(EXCLUSIONS_FILE, out[list(EXCLUSION_COLUMNS)])

    def exclude_segment(
        self,
        athlete_id: str,
        activity_id: str,
        segment_id: int,
        reason: str = "manual",
    ) -> None:
        """Persist a user exclusion for one segment (idempotent upsert)."""
        key = f"{activity_id}:{segment_id}"
        df = self._read_exclusions()
        row = {
            "exclusionKey": key,
            "athleteId": str(athlete_id),
            "activityId": str(activity_id),
            "segmentId": int(segment_id),
            "reason": str(reason),
            "updatedAt": _now_iso(),
        }
        if not df.empty and "exclusionKey" in df.columns:
            df = df[df["exclusionKey"].astype(str) != key]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        self._write_exclusions(df)

    def restore_segment(self, athlete_id: str, activity_id: str, segment_id: int) -> None:
        """Remove a user exclusion for one segment."""
        key = f"{activity_id}:{segment_id}"
        df = self._read_exclusions()
        if df.empty or "exclusionKey" not in df.columns:
            return
        df = df[df["exclusionKey"].astype(str) != key]
        self._write_exclusions(df)

    def excluded_keys(self, athlete_id: str) -> Set[Tuple[str, int]]:
        """Return set of (activityId, segmentId) tuples excluded by this athlete."""
        df = self._read_exclusions()
        if df.empty or "athleteId" not in df.columns:
            return set()
        sub = df[df["athleteId"].astype(str) == str(athlete_id)]
        result: Set[Tuple[str, int]] = set()
        for _, row in sub.iterrows():
            try:
                result.add((str(row["activityId"]), int(row["segmentId"])))
            except (ValueError, TypeError):
                continue
        return result

    # ------------------------------------------------------------------
    # HR profile helper
    # ------------------------------------------------------------------
    def athlete_mass(self, athlete_id: str) -> float | None:
        athletes = self.store.read_csv("athlete.csv")
        if not {"athleteId", "weightKg"}.issubset(athletes):
            return None
        weights = athletes.loc[athletes.athleteId.astype(str) == str(athlete_id), "weightKg"]
        if not weights.empty:
            kg = pd.to_numeric(weights.iloc[0], errors="coerce")
            if pd.notna(kg) and 0 < kg < float("inf"):
                return float(kg)
        return None

    def _athlete_hr_profile(self, athlete_id: Optional[str]) -> Tuple[float, float]:
        hr_rest, hr_max = 55.0, 195.0
        if not athlete_id:
            return hr_rest, hr_max
        try:
            ath = self.store.read_csv("athlete.csv")
            if not ath.empty and "athleteId" in ath.columns:
                row = ath[ath["athleteId"].astype(str) == str(athlete_id)]
                if not row.empty:
                    r = row.iloc[0]
                    hr_rest = float(pd.to_numeric(r.get("hrRest"), errors="coerce") or 55.0)
                    hr_max = float(pd.to_numeric(r.get("hrMax"), errors="coerce") or 195.0)
        except Exception:
            pass
        return hr_rest, hr_max

    # ------------------------------------------------------------------
    # Per-activity compute & cache
    # ------------------------------------------------------------------
    def get_or_compute_activity_climbs(
        self,
        activity_id: str,
        *,
        athlete_id: Optional[str] = None,
        force: bool = False,
    ) -> pd.DataFrame:
        """Read cached climbs for one activity; compute & persist if absent or forced."""
        aid = str(activity_id)
        if not force:
            cached = self.store.read_activity_dataset(CLIMBS_DATASET, aid)
            if not cached.empty:
                cached["activityId"] = aid
                return cached

        # Resolve sport & athlete from activities table
        sport = ""
        resolved_athlete = athlete_id
        try:
            acts = self.store.read_csv("activities.csv")
            if not acts.empty and "activityId" in acts.columns:
                match = acts[acts["activityId"].astype(str) == aid]
                if not match.empty:
                    row = match.iloc[0]
                    sport = normalize_sport_type(row.get("sportType"))
                    if not resolved_athlete:
                        resolved_athlete = str(row.get("athleteId") or "") or None
        except Exception:
            pass

        if sport not in CLIMB_SPORTS:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))

        ts_df = self.store.read_activity_dataset("timeseries", aid)
        if ts_df.empty:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))

        hr_rest, hr_max = self._athlete_hr_profile(resolved_athlete)
        segments = segment_climbs_and_descents(
            ts_df,
            sport=sport,
            hr_rest=hr_rest,
            hr_max=hr_max,
            activity_id=aid,
        )
        if not segments.empty:
            # write_activity_dataset inserts activityId itself — drop it first
            to_write = segments.drop(columns=["activityId"], errors="ignore")
            self.store.write_activity_dataset(CLIMBS_DATASET, aid, to_write)
        return segments

    def ensure_athlete_climbs(
        self,
        athlete_id: str,
        *,
        sports: Sequence[str] = CLIMB_SPORTS,
        force: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> pd.DataFrame:
        """Batch-compute climbs for all eligible athlete activities missing from cache.

        Reads activities.csv, filters to CLIMB_SPORTS with hasTimeseries,
        batch-reads missing timeseries, segments each, and writes results
        in one batch via write_activity_dataset_batch (fast & incremental).
        """
        sport_set = {normalize_sport_type(s) for s in sports}
        try:
            acts = self.store.read_csv("activities.csv")
        except Exception:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))
        if acts.empty or "activityId" not in acts.columns:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))

        acts = acts[acts["athleteId"].astype(str) == str(athlete_id)].copy()
        if acts.empty:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))

        acts["_sport"] = resolve_series_sports(acts)
        acts = acts[acts["_sport"].isin(sport_set)]
        if "hasTimeseries" in acts.columns:
            has_ts = acts["hasTimeseries"].astype(str).str.lower().isin(("true", "1", "yes"))
            acts = acts[has_ts]
        if acts.empty:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))

        hr_rest, hr_max = self._athlete_hr_profile(athlete_id)
        all_ids = acts["activityId"].astype(str).tolist()

        # Determine which activities already have cached climbs
        missing_ids: list[str] = []
        cached_frames: list[pd.DataFrame] = []
        for aid in all_ids:
            if not force and self.store.activity_dataset_exists(CLIMBS_DATASET, aid):
                cached = self.store.read_activity_dataset(CLIMBS_DATASET, aid)
                if not cached.empty:
                    cached["activityId"] = aid
                    cached_frames.append(cached)
                    continue
            missing_ids.append(aid)

        total = len(missing_ids)
        new_frames: list[pd.DataFrame] = []
        for idx, aid in enumerate(missing_ids):
            if progress_callback is not None:
                progress_callback(idx + 1, total)
            try:
                row = acts[acts["activityId"].astype(str) == aid].iloc[0]
                sport = str(row["_sport"])
                ts_df = self.store.read_activity_dataset("timeseries", aid)
                if ts_df.empty:
                    continue
                segments = segment_climbs_and_descents(
                    ts_df,
                    sport=sport,
                    hr_rest=hr_rest,
                    hr_max=hr_max,
                    activity_id=aid,
                )
                if not segments.empty:
                    segments["activityId"] = aid
                    new_frames.append(segments)
            except Exception:
                LOGGER.warning("Failed to segment climbs for activity %s", aid, exc_info=True)
                continue

        # Batch-write all new segments at once
        if new_frames:
            combined = pd.concat(new_frames, ignore_index=True)
            try:
                self.store.write_activity_dataset_batch(CLIMBS_DATASET, combined, replace_all=False)
            except Exception:
                LOGGER.warning("Batch write of climbs failed", exc_info=True)
                for f in new_frames:
                    aid = str(f["activityId"].iloc[0]) if not f.empty else ""
                    if aid:
                        to_write = f.drop(columns=["activityId"], errors="ignore")
                        self.store.write_activity_dataset(CLIMBS_DATASET, aid, to_write)

        frames = cached_frames + new_frames
        if not frames:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))
        return pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------
    # Ranking
    # ------------------------------------------------------------------
    def get_ranking(
        self,
        athlete_id: str,
        *,
        sport: str,
        segment_type: str = "climb",
        min_gain_m: float = 0.0,
        max_gain_m: Optional[float] = None,
        sort_by: str = "vamMovMh",
        include_excluded: bool = False,
        include_anomalies: bool = True,
    ) -> pd.DataFrame:
        """Join cached climbs with activities & exclusions; filter, rank, compute percentiles."""
        sport_norm = normalize_sport_type(sport)
        climbs = self.ensure_athlete_climbs(athlete_id, sports=(sport_norm,))
        if climbs.empty:
            return pd.DataFrame()

        climbs = climbs[climbs["sport"].astype(str) == sport_norm].copy()
        if "segmentType" in climbs.columns:
            climbs = climbs[climbs["segmentType"] == segment_type]
        if climbs.empty:
            return pd.DataFrame()

        # Join with activities for name / startTime
        try:
            acts = self.store.read_csv("activities.csv")
            if not acts.empty and "activityId" in acts.columns:
                keep_cols = [c for c in ("activityId", "name", "startTime", "sportType") if c in acts.columns]
                acts_sub = acts[keep_cols].copy()
                acts_sub["activityId"] = acts_sub["activityId"].astype(str)
                climbs["activityId"] = climbs["activityId"].astype(str)
                climbs = climbs.merge(acts_sub, on="activityId", how="left")
        except Exception:
            pass

        # Join with exclusions
        excluded = self.excluded_keys(athlete_id)
        if "activityId" in climbs.columns and "segmentId" in climbs.columns:
            climbs["isExcluded"] = [
                (str(a), int(s)) in excluded
                for a, s in zip(climbs["activityId"], climbs["segmentId"])
            ]
        else:
            climbs["isExcluded"] = False

        # D+ bucket filter
        gain_col = "elevGainM" if segment_type == "climb" else "elevLossM"
        if gain_col in climbs.columns:
            gains = pd.to_numeric(climbs[gain_col], errors="coerce").fillna(0.0)
            climbs = climbs[gains >= float(min_gain_m)]
            if max_gain_m is not None:
                climbs = climbs[gains <= float(max_gain_m)]

        # Anomaly / exclusion filters
        if not include_anomalies and "isAnomaly" in climbs.columns:
            climbs = climbs[~climbs["isAnomaly"].astype(bool)]
        if not include_excluded:
            climbs = climbs[~climbs["isExcluded"].astype(bool)]

        if climbs.empty:
            return pd.DataFrame()

        climbs = climbs.drop(columns=["wKgEst"], errors="ignore")

        # Sort & rank
        if sort_by in climbs.columns:
            climbs["_sort"] = pd.to_numeric(climbs[sort_by], errors="coerce")
            climbs = climbs.sort_values("_sort", ascending=False, na_position="last")
            climbs = climbs.drop(columns=["_sort"])
        climbs = climbs.reset_index(drop=True)
        climbs["rank"] = range(1, len(climbs) + 1)
        n = len(climbs)
        climbs["rankPercentile"] = [round(100.0 * (1.0 - (r - 1) / max(n, 1)), 1) for r in climbs["rank"]]
        return climbs

    # ------------------------------------------------------------------
    # VMA summary (single-sport & grouped disciplines)
    # ------------------------------------------------------------------
    def _distance_eq_factor(self) -> float:
        distance_eq_factor = 0.01
        try:
            settings = self.store.read_csv("settings.csv")
            if not settings.empty and "distanceEqFactor" in settings.columns:
                val = pd.to_numeric(settings["distanceEqFactor"], errors="coerce").dropna()
                if len(val):
                    distance_eq_factor = float(val.iloc[0])
        except Exception:
            pass
        return distance_eq_factor

    def _annotate_exclusions(self, climbs: pd.DataFrame, athlete_id: str) -> pd.DataFrame:
        out = climbs.copy()
        excluded = self.excluded_keys(athlete_id)
        if "activityId" in out.columns and "segmentId" in out.columns:
            out["isExcluded"] = [
                (str(a), int(s)) in excluded
                for a, s in zip(out["activityId"], out["segmentId"])
            ]
        else:
            out["isExcluded"] = False
        return out

    def _attach_activity_meta(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        try:
            acts = self.store.read_csv("activities.csv")
            if not acts.empty and "activityId" in acts.columns:
                keep_cols = [c for c in ("activityId", "name", "startTime", "sportType") if c in acts.columns]
                acts_sub = acts[keep_cols].copy()
                acts_sub["activityId"] = acts_sub["activityId"].astype(str)
                out["activityId"] = out["activityId"].astype(str)
                out = out.merge(acts_sub, on="activityId", how="left")
        except Exception:
            pass
        return out

    def get_sport_vma_summary(
        self, athlete_id: str, sport: str, *, include_anomalies: bool = True
    ) -> Dict[str, Any]:
        """Estimate uphill VMA for one sport from non-excluded climbs."""
        sport_norm = normalize_sport_type(sport)
        climbs = self.ensure_athlete_climbs(athlete_id, sports=(sport_norm,))
        if climbs.empty:
            return estimate_uphill_vma(pd.DataFrame(), sport=sport_norm)

        climbs = climbs[climbs["sport"].astype(str) == sport_norm].copy()
        climbs = self._annotate_exclusions(climbs, athlete_id)
        return estimate_uphill_vma(
            climbs,
            sport=sport_norm,
            distance_eq_factor=self._distance_eq_factor(),
            exclude_anomalies=not include_anomalies,
        )

    def get_vma_group_climbs(
        self,
        athlete_id: str,
        group_or_sport: str,
        *,
        include_excluded: bool = False,
        include_anomalies: bool = True,
    ) -> pd.DataFrame:
        """Return cached climb segments pooled for a VMA discipline group with metadata & filters."""
        group_sports = vma_group_sports(group_or_sport)
        climbs = self.ensure_athlete_climbs(athlete_id, sports=group_sports)
        if climbs.empty:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))
        climbs = climbs[climbs["sport"].astype(str).isin(group_sports)].copy()
        if climbs.empty:
            return pd.DataFrame(columns=list(SEGMENT_COLUMNS))
        climbs = self._annotate_exclusions(climbs, athlete_id)
        climbs = self._attach_activity_meta(climbs)
        if not include_anomalies and "isAnomaly" in climbs.columns:
            climbs = climbs[~climbs["isAnomaly"].astype(bool)]
        if not include_excluded and "isExcluded" in climbs.columns:
            climbs = climbs[~climbs["isExcluded"].astype(bool)]
        return climbs.reset_index(drop=True)

    def get_vma_group_summary(
        self, athlete_id: str, group_or_sport: str, *, include_anomalies: bool = True
    ) -> Dict[str, Any]:
        """Estimate uphill VMA for a discipline group (Trail+Hike pooled; Ride/Skimo separate)."""
        group_key = vma_group_for_sport(group_or_sport)
        group_sports = vma_group_sports(group_key)
        climbs = self.get_vma_group_climbs(
            athlete_id, group_key, include_excluded=True, include_anomalies=include_anomalies
        )
        summary = estimate_uphill_vma(
            climbs,
            sport=group_key,
            distance_eq_factor=self._distance_eq_factor(),
            exclude_anomalies=not include_anomalies,
        )
        summary["sports"] = list(group_sports)
        return summary

    def get_all_vma_summaries(
        self, athlete_id: str, *, include_anomalies: bool = True
    ) -> Dict[str, Dict[str, Any]]:
        """Estimate uphill VMA for all 3 separated discipline groups."""
        return {
            group_key: self.get_vma_group_summary(
                athlete_id, group_key, include_anomalies=include_anomalies
            )
            for group_key in VMA_GROUPS
        }
