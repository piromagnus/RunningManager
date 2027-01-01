"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Comparability gates and progression physiology for the Similar Activities module:
per-sport Mode B profile gates (distance / D+ / steepness / duration), optional
±HRR intensity control, Minetti GAP aerobic decoupling (Pa:HR), per-activity
progression metrics (EF, Iso-FC, VAM) and Theil-Sen longitudinal trends with
statistical CI guards. Literature-grounded: Minetti et al. (2002) GAP,
Friel aerobic decoupling, Hopkins (2000) slope CI.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from core.metrics.physiological import gap_factor
from core.sports import normalize_sport_type, resolve_series_sports
from modules.similar_activities.fingerprint import haversine_m

# Per-sport Mode B comparability gates ("compare ce qui est comparable uniquement").
# dist_tol / ascent_tol / duration_tol are relative tolerances; ascent compares
# (ascentM + ascent_offset_m) to stay stable on flat outings; steepness gate is
# max(steep_min_m_per_km, steep_tol * target_steepness) in m/km.
PROFILE_GATES: Dict[str, Dict[str, Any]] = {
    "RUN": {
        "dist_tol": 0.15,
        "ascent_tol": 0.25,
        "ascent_offset_m": 50.0,
        "steep_min_m_per_km": 15.0,
        "steep_tol": 0.30,
        "duration_tol": 0.30,
    },
    "TRAIL_RUN": {
        "dist_tol": 0.20,
        "ascent_tol": 0.25,
        "ascent_offset_m": 50.0,
        "steep_min_m_per_km": 25.0,
        "steep_tol": 0.30,
        "duration_tol": 0.35,
    },
    "RIDE": {
        "dist_tol": 0.20,
        "ascent_tol": 0.30,
        "ascent_offset_m": 50.0,
        "steep_min_m_per_km": 20.0,
        "steep_tol": 0.35,
        "duration_tol": 0.40,
    },
    "BACKCOUNTRY_SKI": {
        "dist_tol": 0.25,
        "ascent_tol": 0.20,
        "ascent_offset_m": 50.0,
        "steep_min_m_per_km": None,
        "steep_tol": None,
        "duration_tol": 0.30,
    },
    "HIKE": {
        "dist_tol": 0.25,
        "ascent_tol": 0.20,
        "ascent_offset_m": 50.0,
        "steep_min_m_per_km": None,
        "steep_tol": None,
        "duration_tol": 0.30,
    },
}

DEFAULT_PROFILE_GATES: Dict[str, Any] = {
    "dist_tol": 0.20,
    "ascent_tol": 0.25,
    "ascent_offset_m": 50.0,
    "steep_min_m_per_km": 25.0,
    "steep_tol": 0.35,
    "duration_tol": 0.35,
}

MIN_DISTANCE_KM = 0.5
MIN_MOVING_SEC = 300.0
DEFAULT_HRR_BAND = 0.05
DECOUPLING_MIN_DURATION_SEC = 2700.0
DECOUPLING_MIN_VALID_SHARE = 0.80
DECOUPLING_WARMUP_SEC = 300.0
GAP_FACTOR_MAX_DEVIATION = 0.45
TREND_MIN_N = 5
TREND_MIN_SPAN_DAYS = 56.0
ISO_HR_MAX_DELTA_BPM = 20.0
VAM_MIN_ASCENT_M = 100.0
DEFAULT_DISTANCE_EQ_FACTOR = 0.01

# Metrics where a LOWER value means better progression.
LOWER_IS_BETTER = frozenset({"avgHr", "paHrPct"})


def profile_gates_for(sport: str) -> Dict[str, Any]:
    """Return the Mode B comparability gates for a canonical sport."""
    return dict(PROFILE_GATES.get(normalize_sport_type(sport), DEFAULT_PROFILE_GATES))


def _num(series: Any, index: Any) -> pd.Series:
    return pd.to_numeric(series, errors="coerce") if series is not None else pd.Series(np.nan, index=index)


def _resolve_candidate_sports(cand_df: pd.DataFrame) -> pd.Series:
    if "sport" in cand_df.columns:
        return cand_df["sport"].map(normalize_sport_type)
    resolved = resolve_series_sports(cand_df)
    if not resolved.empty:
        return resolved
    return pd.Series("OTHER", index=cand_df.index, dtype=str)


def _hrr_series(df: pd.DataFrame, hr_rest: float, hr_max: float) -> pd.Series:
    for col in ("hrr", "hrReserveRatio"):
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                return values
    avg_hr = _num(df.get("avgHr"), df.index)
    if hr_max <= hr_rest:
        return pd.Series(np.nan, index=df.index)
    return ((avg_hr - hr_rest) / (hr_max - hr_rest)).clip(lower=0.0, upper=1.2)


def score_profile_similarity(
    target_row: Any,
    cand_df: pd.DataFrame,
    *,
    sport: str,
    hrr_band: Optional[float] = None,
    hr_rest: float = 55.0,
    hr_max: float = 195.0,
) -> pd.DataFrame:
    """Score candidates against a target activity under per-sport Mode B gates.

    Hard gates: exact same canonical sport, ``distanceKm >= 0.5``, ``movingSec >= 300``
    on both sides. Adds ``profileScore`` (0-100) and ``profileMatch`` (bool) plus
    gate-detail columns. When ``hrr_band`` is set (``True`` -> 0.05), an extra
    intensity gate ``|hrr_cand - hrr_target| <= hrr_band`` applies.
    """
    out = cand_df.copy()
    for col in ("profileScore", "profileMatch", "distRatio", "ascentDiffRatio", "steepDiffMPerKm", "durationRatio"):
        out[col] = np.nan if col != "profileMatch" else False
    if out.empty:
        return out

    target_sport = normalize_sport_type(sport)
    gates = profile_gates_for(target_sport)
    target = target_row if isinstance(target_row, pd.Series) else pd.Series(dict(target_row))

    t_dist = float(pd.to_numeric(pd.Series([target.get("distanceKm")]), errors="coerce").iloc[0])
    t_move = float(pd.to_numeric(pd.Series([target.get("movingSec")]), errors="coerce").iloc[0])
    t_ascent = float(pd.to_numeric(pd.Series([target.get("ascentM")]), errors="coerce").fillna(0.0).iloc[0])
    if not (math.isfinite(t_dist) and math.isfinite(t_move)) or t_dist < MIN_DISTANCE_KM or t_move < MIN_MOVING_SEC:
        return out

    band: Optional[float] = None
    if hrr_band is not None:
        band = DEFAULT_HRR_BAND if hrr_band is True else float(hrr_band)

    cand_sports = _resolve_candidate_sports(out)
    c_dist = _num(out.get("distanceKm"), out.index)
    c_move = _num(out.get("movingSec"), out.index)
    c_ascent = _num(out.get("ascentM"), out.index).fillna(0.0)

    hard_ok = (
        (cand_sports == target_sport)
        & (c_dist >= MIN_DISTANCE_KM)
        & (c_move >= MIN_MOVING_SEC)
        & c_dist.notna()
        & c_move.notna()
    )

    offset = float(gates["ascent_offset_m"])
    t_ascent_off = t_ascent + offset
    dist_ratio = c_dist / t_dist
    ascent_diff = (c_ascent + offset - t_ascent_off).abs() / max(t_ascent_off, 1e-9)
    duration_ratio = c_move / t_move

    t_steep = t_ascent / t_dist if t_dist > 0 else 0.0
    c_steep = c_ascent / c_dist.where(c_dist > 0)
    steep_min = gates.get("steep_min_m_per_km")
    steep_tol = gates.get("steep_tol")
    if steep_min is not None and steep_tol is not None:
        steep_allowed = np.maximum(float(steep_min), float(steep_tol) * abs(t_steep))
        steep_diff = (c_steep - t_steep).abs()
        steep_ok = steep_diff <= steep_allowed
        steep_score = (1.0 - steep_diff / pd.Series(steep_allowed, index=out.index).replace(0, np.nan)).clip(0.0, 1.0)
    else:
        steep_diff = pd.Series(0.0, index=out.index)
        steep_ok = pd.Series(True, index=out.index)
        steep_score = pd.Series(1.0, index=out.index)

    dist_ok = (dist_ratio - 1.0).abs() <= float(gates["dist_tol"])
    ascent_ok = ascent_diff <= float(gates["ascent_tol"])
    duration_ok = (duration_ratio - 1.0).abs() <= float(gates["duration_tol"])

    dist_score = (1.0 - (dist_ratio - 1.0).abs() / float(gates["dist_tol"])).clip(0.0, 1.0)
    ascent_score = (1.0 - ascent_diff / float(gates["ascent_tol"])).clip(0.0, 1.0)
    duration_score = (1.0 - (duration_ratio - 1.0).abs() / float(gates["duration_tol"])).clip(0.0, 1.0)

    components = [dist_score, ascent_score, steep_score, duration_score]
    gates_ok = hard_ok & dist_ok & ascent_ok & steep_ok & duration_ok

    if band is not None:
        t_hrr = float(_hrr_series(pd.DataFrame([target]), hr_rest, hr_max).iloc[0])
        c_hrr = _hrr_series(out, hr_rest, hr_max)
        if math.isfinite(t_hrr):
            hrr_diff = (c_hrr - t_hrr).abs()
            intensity_ok = hrr_diff <= band
            intensity_score = (1.0 - hrr_diff / max(band, 1e-9)).clip(0.0, 1.0)
        else:
            intensity_ok = pd.Series(False, index=out.index)
            intensity_score = pd.Series(0.0, index=out.index)
        components.append(intensity_score)
        gates_ok = gates_ok & intensity_ok.fillna(False)

    score = pd.concat(components, axis=1).mean(axis=1) * 100.0
    out["profileScore"] = score.round(1)
    out["profileMatch"] = gates_ok.fillna(False).astype(bool)
    out["distRatio"] = dist_ratio
    out["ascentDiffRatio"] = ascent_diff
    out["steepDiffMPerKm"] = steep_diff
    out["durationRatio"] = duration_ratio
    return out


def compute_activity_aerobic_decoupling(
    ts_df: pd.DataFrame,
    *,
    hr_shift_sec: int = 0,
) -> Optional[float]:
    """Compute Pa:HR aerobic decoupling (%) from an activity timeseries.

    Requires >= 45 min duration and HR & speed valid on >= 80% of samples.
    Uses Minetti GAP speed (``paceKmh * gap_factor(grade)`` clamped to ±0.45,
    raw ``paceKmh`` fallback without elevation), excludes the first 5 min HR
    warm-up, splits remaining moving samples in half by time and returns
    ``(EF_1 / EF_2 - 1) * 100`` with ``EF = mean(gap_speed) / mean(hr)``.
    ``hr_shift_sec`` > 0 aligns HR earlier (HR lags effort).
    """
    if ts_df is None or ts_df.empty or "timestamp" not in ts_df.columns:
        return None
    df = ts_df.copy()
    if len(df) > 600:
        # Deterministic stride downsampling: Pa:HR is a half-mean metric, so a
        # ~600-sample grid is statistically equivalent and keeps queries fast.
        stride = int(math.ceil(len(df) / 600.0))
        df = df.iloc[::stride].reset_index(drop=True)
    ts = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed", utc=True)
    if ts.notna().sum() < 2:
        return None
    t_sec = (ts - ts.min()).dt.total_seconds().to_numpy(dtype=np.float64)
    duration = float(np.nanmax(t_sec) - np.nanmin(t_sec))
    if not math.isfinite(duration) or duration < DECOUPLING_MIN_DURATION_SEC:
        return None

    hr_col = "hr" if "hr" in df.columns else ("hr_smooth" if "hr_smooth" in df.columns else None)
    if hr_col is None or "paceKmh" not in df.columns:
        return None
    hr = pd.to_numeric(df[hr_col], errors="coerce").to_numpy(dtype=np.float64)
    pace = pd.to_numeric(df["paceKmh"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(hr) & np.isfinite(pace) & (hr > 0) & (pace > 0)
    if float(valid.mean()) < DECOUPLING_MIN_VALID_SHARE:
        return None

    # Align HR in time (positive shift = HR lags effort, look HR up earlier).
    if hr_shift_sec:
        valid_hr = np.isfinite(hr)
        if valid_hr.sum() >= 2:
            hr = np.interp(t_sec - float(hr_shift_sec), t_sec[valid_hr], hr[valid_hr])

    # Step distance: GPS Haversine when available, else pace-integrated.
    dt = np.diff(t_sec, prepend=t_sec[0])
    dt = np.where(dt > 0, dt, np.nan)
    if {"lat", "lon"}.issubset(df.columns):
        lat = pd.to_numeric(df["lat"], errors="coerce").to_numpy(dtype=np.float64)
        lon = pd.to_numeric(df["lon"], errors="coerce").to_numpy(dtype=np.float64)
        step_m = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
        step_m = np.concatenate([[0.0], step_m])
        step_m = np.where(np.isfinite(step_m), step_m, 0.0)
    else:
        step_m = pace * np.where(np.isfinite(dt), dt, 0.0) / 3.6
        step_m = np.where(np.isfinite(step_m), step_m, 0.0)

    gap_speed = pace.copy()
    if "elevationM" in df.columns:
        elev = pd.to_numeric(df["elevationM"], errors="coerce").to_numpy(dtype=np.float64)
        elev = pd.Series(elev).interpolate(limit_direction="both").to_numpy(dtype=np.float64)
        d_elev = np.diff(elev, prepend=elev[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            grade = np.where(step_m > 1.0, d_elev / np.maximum(step_m, 1e-9), 0.0)
        grade = np.where(np.isfinite(grade), grade, 0.0)
        grade = np.clip(grade, -0.75, 0.75)
        # Light smoothing to damp GPS elevation noise.
        grade = pd.Series(grade).rolling(5, min_periods=1, center=True).median().to_numpy(dtype=np.float64)
        # Vectorized Minetti GAP: evaluate core gap_factor once per unique
        # 0.01-grade bin (<= 151 calls) instead of per sample.
        grade_binned = np.round(grade, 2)
        unique_grades = np.unique(grade_binned)
        factor_lut = np.array([gap_factor(float(g)) for g in unique_grades], dtype=np.float64)
        factors = factor_lut[np.searchsorted(unique_grades, grade_binned)]
        factors = np.clip(factors, 1.0 - GAP_FACTOR_MAX_DEVIATION, 1.0 + GAP_FACTOR_MAX_DEVIATION)
        gap_speed = pace * factors

    moving = valid & np.isfinite(gap_speed) & (gap_speed > 0.5) & (t_sec >= np.nanmin(t_sec) + DECOUPLING_WARMUP_SEC)
    if int(moving.sum()) < 20:
        return None
    t_mov = t_sec[moving]
    mid_t = 0.5 * (float(t_mov.min()) + float(t_mov.max()))
    first = moving & (t_sec < mid_t)
    second = moving & (t_sec >= mid_t)
    if int(first.sum()) < 10 or int(second.sum()) < 10:
        return None
    hr_1 = float(np.mean(hr[first]))
    hr_2 = float(np.mean(hr[second]))
    sp_1 = float(np.mean(gap_speed[first]))
    sp_2 = float(np.mean(gap_speed[second]))
    if hr_1 <= 0 or hr_2 <= 0 or sp_1 <= 0 or sp_2 <= 0:
        return None
    ef_1 = sp_1 / hr_1
    ef_2 = sp_2 / hr_2
    if ef_2 <= 0:
        return None
    return float((ef_1 / ef_2 - 1.0) * 100.0)


def _theil_sen(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    """Theil-Sen slope fit -> (slope, intercept, ci_low, ci_high); NaNs on failure."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return (np.nan, np.nan, np.nan, np.nan)
    if x.size > 80:
        sel = np.linspace(0, x.size - 1, 80).astype(int)
        x = x[sel]
        y = y[sel]
    try:
        from scipy.stats import theilslopes

        slope, intercept, lo, hi = theilslopes(y, x)
        return (float(slope), float(intercept), float(lo), float(hi))
    except Exception:
        pass
    # Fallback: median of pairwise slopes + normal-approximation CI.
    n = x.size
    slopes = []
    for i in range(0, n - 1, max(1, n // 60)):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        ok = dx != 0
        slopes.extend((dy[ok] / dx[ok]).tolist())
    if not slopes:
        return (np.nan, np.nan, np.nan, np.nan)
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * x))
    resid = y - (intercept + slope * x)
    sigma = float(np.std(resid)) if n > 2 else 0.0
    span = float(x.max() - x.min()) or 1.0
    half = 1.96 * sigma / math.sqrt(max(n, 1)) / (span / max(n, 1)) if sigma > 0 else 0.0
    return (slope, intercept, slope - half, slope + half)


def fit_sport_hr_slope(acts_df: pd.DataFrame, *, min_pairs: int = 5) -> Optional[float]:
    """Fit the speed-vs-HR slope (km/h per bpm) on valid same-sport outings."""
    if acts_df.empty:
        return None
    df = acts_df.copy()
    dist = _num(df.get("distanceKm"), df.index)
    move_h = _num(df.get("movingSec"), df.index) / 3600.0
    avg_hr = _num(df.get("avgHr"), df.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = dist / move_h.replace(0, np.nan)
    valid = np.isfinite(speed) & np.isfinite(avg_hr) & (move_h > 0) & (avg_hr > 0)
    if int(valid.sum()) < min_pairs:
        return None
    slope, _, _, _ = _theil_sen(avg_hr[valid].to_numpy(dtype=np.float64), speed[valid].to_numpy(dtype=np.float64))
    return float(slope) if math.isfinite(slope) else None


def compute_activity_progression_metrics(
    acts_df: pd.DataFrame,
    *,
    hr_rest: float = 55.0,
    hr_max: float = 195.0,
    sport_hr_slope: Optional[float] = None,
    target_hr: Optional[float] = None,
    distance_eq_factor: float = DEFAULT_DISTANCE_EQ_FACTOR,
) -> pd.DataFrame:
    """Enrich activities with progression metrics.

    Adds ``speedKmh``, ``gapSpeedKmh`` (distanceEqKm / movingHours, raw-speed
    fallback), ``hrr``, ``efGap`` (gapSpeed/avgHr), ``efHrr`` (gapSpeed/(hrr*100)),
    ``isoHrSpeedKmh`` (adjusted to ``target_hr`` via ``sport_hr_slope`` — fitted
    internally on the frame when not provided — only when |avgHr-target| <= 20 bpm)
    and ``vamMh`` (ascentM / movingHours when ascentM >= 100).
    """
    df = acts_df.copy()
    for col in ("speedKmh", "gapSpeedKmh", "hrr", "efGap", "efHrr", "isoHrSpeedKmh", "vamMh"):
        if col not in df.columns:
            df[col] = np.nan
    if df.empty:
        return df

    dist = _num(df.get("distanceKm"), df.index)
    move_h = _num(df.get("movingSec"), df.index) / 3600.0
    ascent = _num(df.get("ascentM"), df.index).fillna(0.0)
    avg_hr = _num(df.get("avgHr"), df.index)
    move_h_safe = move_h.replace(0, np.nan)

    df["speedKmh"] = dist / move_h_safe
    if "distanceEqKm" in df.columns:
        dist_eq = _num(df["distanceEqKm"], df.index)
    else:
        dist_eq = pd.Series(np.nan, index=df.index)
    dist_eq = dist_eq.fillna(dist + ascent * float(distance_eq_factor)).fillna(dist)
    gap_speed = dist_eq / move_h_safe
    df["gapSpeedKmh"] = gap_speed.fillna(df["speedKmh"])

    if hr_max > hr_rest:
        df["hrr"] = ((avg_hr - hr_rest) / (hr_max - hr_rest)).clip(lower=0.0, upper=1.2)
    df["efGap"] = df["gapSpeedKmh"] / avg_hr.replace(0, np.nan)
    df["efHrr"] = df["gapSpeedKmh"] / (df["hrr"] * 100.0).replace(0, np.nan)

    if target_hr is not None and math.isfinite(float(target_hr)):
        slope = sport_hr_slope
        if slope is None or not math.isfinite(float(slope)):
            slope = fit_sport_hr_slope(df)
        if slope is not None and math.isfinite(float(slope)):
            delta = float(target_hr) - avg_hr
            iso = df["gapSpeedKmh"] + float(slope) * delta
            df["isoHrSpeedKmh"] = iso.where(delta.abs() <= ISO_HR_MAX_DELTA_BPM)

    vam = ascent / move_h_safe
    df["vamMh"] = vam.where(ascent >= VAM_MIN_ASCENT_M)
    return df


def compute_longitudinal_trend(
    matched_df: pd.DataFrame,
    metric_col: str,
    *,
    current_activity_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Theil-Sen longitudinal trend of ``metric_col`` over matched outings.

    Requires n >= 5 and span >= 56 days for a fitted slope; ``significant`` is
    True only when the 95% slope CI excludes 0. ``direction`` is ``improving`` /
    ``declining`` / ``stable`` / ``insufficient`` (lower is better for ``avgHr``
    and ``paHrPct``). Returns deltas vs first/median, PR flag and trendline
    endpoints (``trend_x`` ISO dates, ``trend_y`` fitted values).
    """
    result: Dict[str, Any] = {
        "n": 0,
        "span_days": 0.0,
        "slope_per_month": None,
        "slope_per_year_pct": None,
        "ci_low": None,
        "ci_high": None,
        "significant": False,
        "direction": "insufficient",
        "delta_vs_first_pct": None,
        "delta_vs_median_pct": None,
        "is_pr": False,
        "trend_x": [],
        "trend_y": [],
        "lower_is_better": metric_col in LOWER_IS_BETTER,
    }
    if matched_df.empty or metric_col not in matched_df.columns:
        return result
    date_col = next((c for c in ("startTime", "startDate", "date") if c in matched_df.columns), None)
    if date_col is None:
        return result
    # Numpy-only prep (no DataFrame copies) keeps trend scans sub-ms.
    dates = pd.to_datetime(matched_df[date_col], errors="coerce", format="mixed", utc=True)
    metrics = pd.to_numeric(matched_df[metric_col], errors="coerce")
    mask = (dates.notna() & metrics.notna()).to_numpy()
    if not mask.any():
        return result
    if getattr(dates.dt, "tz", None) is not None:
        dvals = dates.dt.tz_convert(None).to_numpy()[mask]
    else:
        dvals = dates.to_numpy()[mask]
    y = metrics.to_numpy(dtype=np.float64)[mask]
    order = np.argsort(dvals, kind="stable")
    dvals = dvals[order]
    y = y[order]
    id_col = "activityId" if "activityId" in matched_df.columns else None
    ids = matched_df[id_col].astype(str).to_numpy()[mask][order] if id_col else None
    n = len(y)
    if n == 0:
        return result

    days = (dvals - dvals[0]) / np.timedelta64(1, "D")
    days = days.astype(np.float64)
    span = float(days.max()) if n > 1 else 0.0
    result["n"] = int(n)
    result["span_days"] = span

    ref_pos = n - 1
    if current_activity_id is not None and ids is not None:
        hits = np.flatnonzero(ids == str(current_activity_id))
        if hits.size:
            ref_pos = int(hits[-1])
    ref = float(y[ref_pos])
    first = float(y[0])
    median = float(np.median(y))
    if first != 0:
        result["delta_vs_first_pct"] = (ref - first) / abs(first) * 100.0
    if median != 0:
        result["delta_vs_median_pct"] = (ref - median) / abs(median) * 100.0
    lower_better = metric_col in LOWER_IS_BETTER
    result["is_pr"] = bool(ref <= float(np.min(y)) if lower_better else ref >= float(np.max(y)))

    if n >= TREND_MIN_N and span >= TREND_MIN_SPAN_DAYS:
        slope, intercept, lo, hi = _theil_sen(days, y)
        if math.isfinite(slope):
            days_per_month = 365.25 / 12.0
            slope_month = slope * days_per_month
            ci_low = lo * days_per_month
            ci_high = hi * days_per_month
            mean_y = float(np.mean(y))
            result["slope_per_month"] = slope_month
            result["ci_low"] = ci_low
            result["ci_high"] = ci_high
            if mean_y != 0:
                result["slope_per_year_pct"] = slope * 365.25 / abs(mean_y) * 100.0
            significant = bool((ci_low > 0.0) or (ci_high < 0.0))
            result["significant"] = significant
            if significant:
                improving = (slope > 0.0) != lower_better
                result["direction"] = "improving" if improving else "declining"
            else:
                result["direction"] = "stable"
            result["trend_x"] = [
                pd.Timestamp(dvals[0]).strftime("%Y-%m-%d"),
                pd.Timestamp(dvals[-1]).strftime("%Y-%m-%d"),
            ]
            result["trend_y"] = [
                float(intercept + slope * float(days[0])),
                float(intercept + slope * float(days[-1])),
            ]
    return result
