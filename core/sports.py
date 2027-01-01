"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Canonical sport-type normalization, default analytics sport configuration,
filtered-sport summaries, and sport-filtered daily load aggregation.

Merges identical sport types across Strava/Garmin/case/spacing variations
(e.g. "BackcountrySki", "back country ski", "BACKCOUNTRY_SKI", "backcountry_skiing"
-> "BACKCOUNTRY_SKI") so filters and charts never show duplicate sports.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

# Default sports included in Analytics, Dashboard, and Activities filters.
# Overridable via DEFAULT_ANALYTICS_SPORTS in .env or Settings -> Coach & Données.
DEFAULT_ANALYTICS_SPORTS: Tuple[str, ...] = (
    "RUN",
    "TRAIL_RUN",
    "RIDE",
    "BACKCOUNTRY_SKI",
    "SOCCER",
    "HIKE",
)

# Canonical display order (primary defaults first, then common secondary sports)
CANONICAL_SPORT_ORDER: Tuple[str, ...] = (
    "RUN",
    "TRAIL_RUN",
    "RIDE",
    "BACKCOUNTRY_SKI",
    "SOCCER",
    "HIKE",
    "ALPINE_SKI",
    "NORDIC_SKI",
    "SWIM",
    "STRENGTH_TRAINING",
    "ROCK_CLIMBING",
    "BOULDERING",
    "INDOOR_CLIMBING",
    "WORKOUT",
    "ROWING",
    "KAYAKING",
    "TABLE_TENNIS",
    "BADMINTON",
    "VOLLEYBALL",
    "MULTI_SPORT",
)

# Lowercase alphanumeric-only (no spaces/underscores/hyphens) -> canonical sport code
_SPORT_ALIASES: Dict[str, str] = {
    # Running
    "run": "RUN",
    "running": "RUN",
    "streetrunning": "RUN",
    "trackrunning": "RUN",
    "treadmillrunning": "RUN",
    "indoorrunning": "RUN",
    # Trail running
    "trailrun": "TRAIL_RUN",
    "trailrunning": "TRAIL_RUN",
    "trail": "TRAIL_RUN",
    # Cycling
    "ride": "RIDE",
    "cycling": "RIDE",
    "bike": "RIDE",
    "biking": "RIDE",
    "virtualride": "RIDE",
    "indoorcycling": "RIDE",
    "roadbiking": "RIDE",
    "mountainbiking": "RIDE",
    "gravelcycling": "RIDE",
    "ebikeride": "RIDE",
    # Backcountry skiing / ski touring
    "backcountryski": "BACKCOUNTRY_SKI",
    "backcountryskiing": "BACKCOUNTRY_SKI",
    "skitouring": "BACKCOUNTRY_SKI",
    "skitour": "BACKCOUNTRY_SKI",
    "skimo": "BACKCOUNTRY_SKI",
    # Hiking / walking
    "hike": "HIKE",
    "hiking": "HIKE",
    "walk": "HIKE",
    "walking": "HIKE",
    # Soccer / football
    "soccer": "SOCCER",
    "football": "SOCCER",
    # Alpine / resort skiing
    "alpineski": "ALPINE_SKI",
    "alpineskiing": "ALPINE_SKI",
    "resortskiing": "ALPINE_SKI",
    "resortski": "ALPINE_SKI",
    "downhillskiing": "ALPINE_SKI",
    # Nordic / cross-country skiing
    "nordicski": "NORDIC_SKI",
    "nordicskiing": "NORDIC_SKI",
    "crosscountryskiing": "NORDIC_SKI",
    "crosscountryski": "NORDIC_SKI",
    # Swimming
    "swim": "SWIM",
    "swimming": "SWIM",
    "lapswimming": "SWIM",
    "openwaterswimming": "SWIM",
    "poolswim": "SWIM",
    # Strength / weights
    "weighttraining": "STRENGTH_TRAINING",
    "strengthtraining": "STRENGTH_TRAINING",
    "weights": "STRENGTH_TRAINING",
    # Climbing
    "rockclimbing": "ROCK_CLIMBING",
    "climbing": "ROCK_CLIMBING",
    "bouldering": "BOULDERING",
    "indoorclimbing": "INDOOR_CLIMBING",
    # Other common sports
    "workout": "WORKOUT",
    "rowing": "ROWING",
    "indoorrowing": "ROWING",
    "kayaking": "KAYAKING",
    "tabletennis": "TABLE_TENNIS",
    "pingpong": "TABLE_TENNIS",
    "badminton": "BADMINTON",
    "volleyball": "VOLLEYBALL",
    "multisport": "MULTI_SPORT",
}

SPORT_LABELS_FR: Dict[str, str] = {
    "RUN": "Course",
    "TRAIL_RUN": "Trail",
    "RIDE": "Cyclisme",
    "BACKCOUNTRY_SKI": "Ski de rando",
    "SOCCER": "Football",
    "HIKE": "Randonnée",
    "ALPINE_SKI": "Ski alpin",
    "NORDIC_SKI": "Ski nordique",
    "SWIM": "Natation",
    "STRENGTH_TRAINING": "Musculation",
    "ROCK_CLIMBING": "Escalade",
    "BOULDERING": "Bloc",
    "INDOOR_CLIMBING": "Escalade en salle",
    "WORKOUT": "Workout",
    "ROWING": "Aviron",
    "KAYAKING": "Kayak",
    "TABLE_TENNIS": "Tennis de table",
    "BADMINTON": "Badminton",
    "VOLLEYBALL": "Volleyball",
    "MULTI_SPORT": "Multisport",
    "OTHER": "Autre",
}

SPORT_COLORS_MAP: Dict[str, str] = {
    "RUN": "#38BDF8",
    "TRAIL_RUN": "#10B981",
    "RIDE": "#F97316",
    "BACKCOUNTRY_SKI": "#06B6D4",
    "SOCCER": "#22C55E",
    "HIKE": "#FBBF24",
    "ALPINE_SKI": "#60A5FA",
    "NORDIC_SKI": "#34D399",
    "SWIM": "#0EA5E9",
    "STRENGTH_TRAINING": "#A78BFA",
    "ROCK_CLIMBING": "#FB7185",
    "BOULDERING": "#F472B6",
    "INDOOR_CLIMBING": "#E879F9",
    "WORKOUT": "#C084FC",
    "ROWING": "#2DD4BF",
    "KAYAKING": "#14B8A6",
    "TABLE_TENNIS": "#F59E0B",
    "BADMINTON": "#FACC15",
    "VOLLEYBALL": "#FB923C",
    "MULTI_SPORT": "#818CF8",
    "OTHER": "#94A3B8",
}

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]+")


def normalize_sport_type(raw: Any) -> str:
    """Normalize any sport string to a canonical UPPER_SNAKE_CASE code.

    Merges CamelCase, spaces, hyphens, underscores, mixed case, and known
    Strava/Garmin synonyms (e.g. `BackcountrySki`, `back country ski`,
    `BACKCOUNTRY_SKI`, `backcountry_skiing` -> `BACKCOUNTRY_SKI`).
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "OTHER"
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return "OTHER"

    compact = _NON_ALNUM_RE.sub("", text).lower()
    if compact in _SPORT_ALIASES:
        return _SPORT_ALIASES[compact]

    # Keyword catch for ski touring / backcountry variations not explicitly listed
    if "ski" in compact and ("backcountry" in compact or "touring" in compact):
        return "BACKCOUNTRY_SKI"

    # Generic CamelCase + separator normalization to UPPER_SNAKE_CASE
    spaced = _CAMEL_BOUNDARY_RE.sub("_", text)
    snake = _NON_ALNUM_RE.sub("_", spaced).strip("_").upper()
    return snake or "OTHER"


def normalize_sport_list(values: Iterable[Any]) -> List[str]:
    """Normalize and deduplicate an iterable of sport names while preserving order."""
    seen: set[str] = set()
    out: List[str] = []
    for val in values:
        code = normalize_sport_type(val)
        if code and code not in seen:
            seen.add(code)
            out.append(code)
    return out


def parse_sports_config_value(raw: Any, fallback: Sequence[str] = DEFAULT_ANALYTICS_SPORTS) -> List[str]:
    """Parse comma-separated or list-based sport configuration into canonical codes."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return list(fallback)
    if isinstance(raw, (list, tuple, set)):
        parsed = normalize_sport_list(raw)
        return parsed if parsed else list(fallback)
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none"}:
        return list(fallback)
    parts = [p.strip() for p in text.split(",") if p.strip()]
    parsed = normalize_sport_list(parts)
    return parsed if parsed else list(fallback)


def serialize_sports_config_value(sports: Sequence[str]) -> str:
    """Serialize canonical sport codes to comma-separated storage format."""
    return ",".join(normalize_sport_list(sports))


def sport_label(code: str) -> str:
    """Return human-friendly French label for a canonical sport code."""
    canon = normalize_sport_type(code)
    if canon in SPORT_LABELS_FR:
        return SPORT_LABELS_FR[canon]
    return canon.replace("_", " ").title()


def sport_color(code: str, idx: int = 0) -> str:
    """Return deterministic hex color for a canonical sport code."""
    canon = normalize_sport_type(code)
    if canon in SPORT_COLORS_MAP:
        return SPORT_COLORS_MAP[canon]
    fallback = ["#38BDF8", "#10B981", "#F97316", "#A78BFA", "#FBBF24", "#FB7185", "#06B6D4"]
    return fallback[idx % len(fallback)]


def sort_sport_codes(codes: Iterable[str]) -> List[str]:
    """Sort canonical sport codes putting defaults/primary sports first, then alphabetically."""
    order = {code: idx for idx, code in enumerate(CANONICAL_SPORT_ORDER)}
    unique = normalize_sport_list(codes)
    return sorted(unique, key=lambda c: (order.get(c, len(order)), sport_label(c)))


def resolve_row_sport(row: Any) -> str:
    """Resolve canonical sport for a DataFrame row using sportType first, then category."""
    st_val = row.get("sportType") if hasattr(row, "get") else None
    cat_val = row.get("category") if hasattr(row, "get") else None
    canon = normalize_sport_type(st_val)
    if canon != "OTHER":
        return canon
    return normalize_sport_type(cat_val)


def resolve_series_sports(df: pd.DataFrame) -> pd.Series:
    """Vectorized canonical sport resolution for a DataFrame with sportType and/or category."""
    if df.empty:
        return pd.Series(dtype=str)
    has_st = "sportType" in df.columns
    has_cat = "category" in df.columns
    if has_st and has_cat:
        st_norm = df["sportType"].map(normalize_sport_type)
        cat_norm = df["category"].map(normalize_sport_type)
        return st_norm.where(st_norm != "OTHER", cat_norm)
    if has_st:
        return df["sportType"].map(normalize_sport_type)
    if has_cat:
        return df["category"].map(normalize_sport_type)
    return pd.Series(["OTHER"] * len(df), index=df.index, dtype=str)


def load_configured_default_sports(api: Any) -> List[str]:
    """Load default selected sports from Settings (`analyticsActivityTypes`) or Config."""
    cfg_defaults = list(getattr(getattr(api, "config", None), "default_analytics_sports", DEFAULT_ANALYTICS_SPORTS))
    try:
        from persistence.repositories import SettingsRepo

        row = SettingsRepo(api.store).get("coach-1") or {}
        raw = row.get("analyticsActivityTypes")
        if raw is not None and str(raw).strip() and str(raw).strip().lower() != "nan":
            return parse_sports_config_value(raw, fallback=cfg_defaults)
    except Exception:
        pass
    return cfg_defaults


def save_configured_default_sports(api: Any, sports: Sequence[str]) -> List[str]:
    """Persist default selected sports to Settings (`analyticsActivityTypes`)."""
    from persistence.repositories import SettingsRepo

    cleaned = normalize_sport_list(sports)
    repo = SettingsRepo(api.store)
    existing = repo.get("coach-1") or {"coachId": "coach-1"}
    payload = dict(existing)
    payload["coachId"] = "coach-1"
    payload["analyticsActivityTypes"] = serialize_sports_config_value(cleaned)
    repo.update("coach-1", payload)
    return cleaned


def build_filtered_out_sports_summary(
    acts_df: pd.DataFrame,
    selected_sports: Sequence[str],
    *,
    start_date: Optional[Any] = None,
    end_date: Optional[Any] = None,
    date_col: str = "startDate",
) -> pd.DataFrame:
    """Summarize activities excluded by the current sport selection.

    Returns columns: sport, label, count, hours, trimp, distanceKm sorted by count desc.
    """
    cols = ["sport", "label", "count", "hours", "trimp", "distanceKm"]
    if acts_df.empty:
        return pd.DataFrame(columns=cols)

    df = acts_df.copy()
    if start_date is not None or end_date is not None:
        dcol = date_col if date_col in df.columns else ("startTime" if "startTime" in df.columns else None)
        if dcol is not None:
            dts = pd.to_datetime(df[dcol], errors="coerce", format="mixed").dt.normalize()
            if start_date is not None:
                df = df[dts >= pd.Timestamp(start_date)]
                dts = dts.loc[df.index]
            if end_date is not None:
                df = df[dts <= pd.Timestamp(end_date)]
    if df.empty:
        return pd.DataFrame(columns=cols)

    df["_sport"] = resolve_series_sports(df)
    selected_set = set(normalize_sport_list(selected_sports))
    excluded = df[~df["_sport"].isin(selected_set)].copy()
    if excluded.empty:
        return pd.DataFrame(columns=cols)

    dur_col = "timeSec" if "timeSec" in excluded.columns else ("movingSec" if "movingSec" in excluded.columns else None)
    excluded["_hours"] = (
        pd.to_numeric(excluded[dur_col], errors="coerce").fillna(0.0) / 3600.0
        if dur_col
        else 0.0
    )
    excluded["_trimp"] = pd.to_numeric(excluded.get("trimp", 0.0), errors="coerce").fillna(0.0)
    excluded["_dist"] = pd.to_numeric(excluded.get("distanceKm", 0.0), errors="coerce").fillna(0.0)

    grouped = (
        excluded.groupby("_sport", as_index=False)
        .agg(
            count=("_sport", "count"),
            hours=("_hours", "sum"),
            trimp=("_trimp", "sum"),
            distanceKm=("_dist", "sum"),
        )
        .rename(columns={"_sport": "sport"})
    )
    grouped["label"] = grouped["sport"].map(sport_label)
    grouped["hours"] = grouped["hours"].round(1)
    grouped["trimp"] = grouped["trimp"].round(1)
    grouped["distanceKm"] = grouped["distanceKm"].round(1)
    return grouped[cols].sort_values(["count", "hours"], ascending=[False, False]).reset_index(drop=True)


def build_sport_filtered_daily_metrics(
    activities_metrics_df: pd.DataFrame,
    selected_sports: Sequence[str],
) -> pd.DataFrame:
    """Aggregate per-activity metrics into a continuous daily load frame for Dashboard charts.

    Computes daily sums (`distanceKm`, `distanceEqKm`, `trimp`, `timeSec`) plus
    7-day acute and 28-day chronic rolling means matching `daily_metrics.csv` columns.
    """
    empty_cols = [
        "date",
        "distanceKm",
        "distanceEqKm",
        "trimp",
        "timeSec",
        "acuteTrimp",
        "chronicTrimp",
        "acuteDistanceEqKm",
        "chronicDistanceEqKm",
        "acuteDistanceKm",
        "chronicDistanceKm",
    ]
    if activities_metrics_df.empty:
        return pd.DataFrame(columns=empty_cols)

    df = activities_metrics_df.copy()
    df["_sport"] = resolve_series_sports(df)
    if selected_sports:
        allowed = set(normalize_sport_list(selected_sports))
        df = df[df["_sport"].isin(allowed)]
    if df.empty:
        return pd.DataFrame(columns=empty_cols)

    df["_date"] = pd.to_datetime(df.get("startDate"), errors="coerce", format="mixed").dt.normalize()
    df = df[df["_date"].notna()]
    if df.empty:
        return pd.DataFrame(columns=empty_cols)

    for col in ("distanceKm", "distanceEqKm", "trimp", "timeSec"):
        df[col] = pd.to_numeric(df.get(col, 0.0), errors="coerce").fillna(0.0)

    grouped = (
        df.groupby("_date", as_index=False)[["distanceKm", "distanceEqKm", "trimp", "timeSec"]]
        .sum()
        .sort_values("_date")
    )
    full_idx = pd.date_range(grouped["_date"].min(), grouped["_date"].max(), freq="D")
    daily = (
        grouped.set_index("_date")
        .reindex(full_idx, fill_value=0.0)
        .rename_axis("_date")
        .reset_index()
    )
    daily["date"] = daily["_date"].dt.strftime("%Y-%m-%d")

    for col in ("trimp", "distanceEqKm", "distanceKm"):
        cap = col[0].upper() + col[1:]
        daily[f"acute{cap}"] = daily[col].rolling(7, min_periods=1).mean()
        daily[f"chronic{cap}"] = daily[col].rolling(28, min_periods=1).mean()

    return daily[empty_cols].reset_index(drop=True)
