"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Climb/descent segmentation and vertical performance metrics for
BACKCOUNTRY_SKI, TRAIL_RUN, HIKE, and RIDE activities.

Pipeline: GPS/Haversine distance -> barometric spike filter -> spatial-scale
centered rolling-median smoothing -> uniform 10 m distance grid -> activity-adaptive
3-stage hybrid segmentation:
  1. Adaptive prominence scale:
     - Detects steep hill-repeat workouts (e.g. 6-12x 20-30 m steep reps) and
       uses fine granularity (12-25 m) so every interval rep is captured.
     - Scales macro prominence to ~10% of the activity elevation span (clamped
       per sport) on mountain/endurance outings so major climbs & descents
       stay clean (1M/1D on single-col outings, true cols on ultras).
  2. Symmetric macro-merge: absorbs minor counter-moves (< effective prominence)
     both inside big climbs (dips) and inside big descents (bumps).
  3. Step-budgeted grade-threshold edge trimming: strips flat valley approaches
     and summit plateaus for sharp avgGrade/VAM while capping D+ loss <= 3%.
-> exact per-segment cumulative smoothed D+ and D- -> vertical metrics & 3-group
uphill VMA estimation (Trail+Rando pooled; Ride & Skimo separate).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from core.metrics.physiological import minetti_running_cost

CLIMB_SPORTS: Tuple[str, ...] = ("BACKCOUNTRY_SKI", "TRAIL_RUN", "HIKE", "RIDE")

# Uphill VMA discipline groups: Trail + Hike pooled; Cycling and Skimo strictly separate.
VMA_GROUPS: Dict[str, Tuple[str, ...]] = {
    "FOOT_UPHILL": ("TRAIL_RUN", "HIKE"),
    "RIDE": ("RIDE",),
    "BACKCOUNTRY_SKI": ("BACKCOUNTRY_SKI",),
}

VMA_GROUP_LABELS: Dict[str, str] = {
    "FOOT_UPHILL": "Trail + Rando",
    "RIDE": "Cyclisme",
    "BACKCOUNTRY_SKI": "Ski de rando",
}

SPORT_CLIMB_PARAMS: Dict[str, Dict[str, float]] = {
    "BACKCOUNTRY_SKI": {
        "smooth_s": 22.0,
        "prominence_m": 30.0,
        "prom_frac": 0.10,
        "prom_max_m": 150.0,
        "min_gain_m": 25.0,
        "min_dist_m": 100.0,
        "trim_grade": 0.05,
        "grade_window_m": 100.0,
        "trim_max_loss_frac": 0.03,
        "pause_kmh": 1.5,
        "max_grade": 0.60,
        "vam_low": 150.0,
        "vam_high": 1000.0,
    },
    "TRAIL_RUN": {
        "smooth_s": 16.0,
        "prominence_m": 20.0,
        "prom_frac": 0.10,
        "prom_max_m": 120.0,
        "min_gain_m": 18.0,
        "min_dist_m": 80.0,
        "trim_grade": 0.04,
        "grade_window_m": 100.0,
        "trim_max_loss_frac": 0.03,
        "pause_kmh": 1.5,
        "max_grade": 0.50,
        "vam_low": 200.0,
        "vam_high": 1800.0,
    },
    "HIKE": {
        "smooth_s": 30.0,
        "prominence_m": 25.0,
        "prom_frac": 0.10,
        "prom_max_m": 120.0,
        "min_gain_m": 20.0,
        "min_dist_m": 100.0,
        "trim_grade": 0.04,
        "grade_window_m": 100.0,
        "trim_max_loss_frac": 0.03,
        "pause_kmh": 1.0,
        "max_grade": 0.60,
        "vam_low": 100.0,
        "vam_high": 1000.0,
    },
    "RIDE": {
        "smooth_s": 8.0,
        "prominence_m": 20.0,
        "prom_frac": 0.10,
        "prom_max_m": 150.0,
        "min_gain_m": 15.0,
        "min_dist_m": 150.0,
        "trim_grade": 0.025,
        "grade_window_m": 150.0,
        "trim_max_loss_frac": 0.03,
        "pause_kmh": 2.0,
        "max_grade": 0.25,
        "vam_low": 200.0,
        "vam_high": 1500.0,
    },
}

# ASC speed-equivalent factors: km/h-eq per (m+/h) of VAM.
# 100 m of D+ ~ 1 km effort on trail (distanceEqFactor=0.01), steeper for skimo/ride.
ASC_FACTOR_BY_SPORT: Dict[str, float] = {
    "BACKCOUNTRY_SKI": 0.012,
    "TRAIL_RUN": 0.01,
    "HIKE": 0.01,
    "FOOT_UPHILL": 0.01,
    "RIDE": 0.02,
}


ANOMALY_REASON_LABELS: Dict[str, str] = {
    "vam_anomaly": "VAM hors plage",
    "grade_outlier": "Pente extrême",
    "hr_anomaly": "FC anormale",
    "pause_dominated": "Pauses > 50%",
}


def format_anomaly_reasons(raw_reasons: Any) -> str:
    """Format comma-separated anomaly reason codes into concise French labels."""
    if raw_reasons is None or (isinstance(raw_reasons, float) and math.isnan(raw_reasons)):
        return ""
    codes = [c.strip() for c in str(raw_reasons).split(",") if c.strip()]
    if not codes:
        return ""
    return ", ".join(ANOMALY_REASON_LABELS.get(c, c) for c in codes)


def vma_group_for_sport(sport: str) -> str:
    """Map a canonical sport (or group key) to its uphill VMA discipline group."""
    key = str(sport or "").upper().strip()
    if key in VMA_GROUPS:
        return key
    for group_key, members in VMA_GROUPS.items():
        if key in members:
            return group_key
    return key


def vma_group_sports(group_or_sport: str) -> Tuple[str, ...]:
    """Return the canonical sports pooled into a VMA discipline group."""
    group = vma_group_for_sport(group_or_sport)
    return VMA_GROUPS.get(group, (group,))


def vma_group_label(group_or_sport: str) -> str:
    """Return the French display label for a VMA discipline group."""
    group = vma_group_for_sport(group_or_sport)
    return VMA_GROUP_LABELS.get(group, group)

_EARTH_RADIUS_M = 6_371_000.0
_MAX_GPS_SPEED_KMH = 80.0
_GRID_STEP_M = 10.0
_SPIKE_ABS_M = 10.0
_SPIKE_MAD_FACTOR = 5.0
_MINMovingSec_FOR_VMA = 180.0
_MIN_GAIN_FOR_VMA = 30.0
_WALK_TERRITORY_GRADE = 0.28  # Giovanelli et al. 2016: walking becomes cheaper above ~28% grade
_VMA_DURATION_BINS_MIN = ((3.0, 6.0), (6.0, 12.0), (12.0, 25.0), (25.0, 60.0), (60.0, 180.0))
_VMA_REF_DURATION_MIN = 6.0

SEGMENT_COLUMNS: Tuple[str, ...] = (
    "activityId",
    "segmentId",
    "segmentType",
    "startKm",
    "endKm",
    "distanceKm",
    "elevGainM",
    "elevLossM",
    "startAltM",
    "endAltM",
    "elapsedSec",
    "movingSec",
    "pauseSec",
    "vamMovMh",
    "vamElaMh",
    "descentMovMh",
    "descentElaMh",
    "avgGrade",
    "maxGrade",
    "avgSpeedKmh",
    "speedEqKmh",
    "meanHr",
    "maxHr",
    "meanHrr",
    "vceMhPerPctHrr",
    "wKgEst",
    "isWalkTerritory",
    "isAnomaly",
    "anomalyReasons",
    "sport",
)


def _empty_segments(activity_id: str = "", sport: str = "") -> pd.DataFrame:
    df = pd.DataFrame(columns=list(SEGMENT_COLUMNS))
    if activity_id:
        df["activityId"] = pd.Series(dtype=str)
    if sport:
        df["sport"] = pd.Series(dtype=str)
    return df


def _haversine_m(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized Haversine distance in meters between consecutive points."""
    r = _EARTH_RADIUS_M
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _compute_step_distances_m(df: pd.DataFrame, dt_sec: np.ndarray) -> np.ndarray:
    """Per-step distance in meters: Haversine GPS with jump filter, fallback paceKmh*dt."""
    n = len(df)
    step_m = np.zeros(n, dtype=float)
    has_gps = "lat" in df.columns and "lon" in df.columns
    if has_gps:
        lat = pd.to_numeric(df["lat"], errors="coerce").to_numpy(dtype=float)
        lon = pd.to_numeric(df["lon"], errors="coerce").to_numpy(dtype=float)
        valid_gps = np.isfinite(lat) & np.isfinite(lon)
        if valid_gps.sum() >= 2:
            lat_valid = np.where(valid_gps, lat, np.nan)
            lon_valid = np.where(valid_gps, lon, np.nan)
            # Forward-fill NaN GPS so consecutive valid points still chain
            lat_f = pd.Series(lat_valid).ffill().to_numpy(dtype=float)
            lon_f = pd.Series(lon_valid).ffill().to_numpy(dtype=float)
            d = _haversine_m(lat_f[:-1], lon_f[:-1], lat_f[1:], lon_f[1:])
            d[~np.isfinite(d)] = 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                implied_speed = np.where(dt_sec[1:] > 0, d / dt_sec[1:] * 3.6, 0.0)
            # GPS jump filter: drop implausible teleport steps
            jump_mask = implied_speed > _MAX_GPS_SPEED_KMH
            d[jump_mask] = 0.0
            step_m[1:] = d
            return step_m
    # Fallback: paceKmh * dt
    if "paceKmh" in df.columns:
        pace = pd.to_numeric(df["paceKmh"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        pace = np.clip(pace, 0.0, None)
        step_m = pace / 3.6 * dt_sec
    return step_m


def _filter_barometric_spikes(elev: np.ndarray) -> np.ndarray:
    """Replace barometric spike points (|de| > 10m AND > 5*MAD) via linear interpolation."""
    e = elev.astype(float).copy()
    if len(e) < 3:
        return e
    de = np.abs(np.diff(e, prepend=e[0]))
    median_de = float(np.nanmedian(de))
    mad = float(np.nanmedian(np.abs(de - median_de)))
    threshold = max(_SPIKE_ABS_M, _SPIKE_MAD_FACTOR * max(mad, 1e-6))
    spike_mask = (de > _SPIKE_ABS_M) & (de > threshold)
    if not spike_mask.any():
        return e
    clean = e.copy()
    clean[spike_mask] = np.nan
    series = pd.Series(clean)
    series = series.interpolate(method="linear", limit_direction="both")
    return series.to_numpy(dtype=float)


def _resample_to_distance_grid(
    cum_dist_m: np.ndarray,
    values: Dict[str, np.ndarray],
    *,
    grid_step_m: float = _GRID_STEP_M,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Resample irregular distance-series onto a uniform distance grid via linear interpolation."""
    total_m = float(cum_dist_m[-1]) if len(cum_dist_m) else 0.0
    if total_m <= 0:
        return np.array([0.0]), {k: np.array([v[0] if len(v) else 0.0]) for k, v in values.items()}
    n_points = max(2, int(math.ceil(total_m / grid_step_m)) + 1)
    grid = np.linspace(0.0, total_m, n_points)
    out: Dict[str, np.ndarray] = {}
    for key, arr in values.items():
        arr = np.asarray(arr, dtype=float)
        # Collapse duplicate distance points (stationary periods) by taking the last value
        unique_dist, unique_idx = np.unique(cum_dist_m, return_index=True)
        if len(unique_dist) < 2:
            out[key] = np.full(n_points, arr[0] if len(arr) else 0.0)
            continue
        unique_vals = arr[unique_idx]
        out[key] = np.interp(grid, unique_dist, unique_vals)
    return grid, out


def _merge_same_sign_spans(spans: list[list[Any]]) -> list[list[Any]]:
    """Collapse consecutive spans that share the same climb/descent direction."""
    if not spans:
        return []
    merged: list[list[Any]] = [spans[0][:]]
    for span in spans[1:]:
        if span[2] == merged[-1][2]:
            merged[-1][1] = span[1]
        else:
            merged.append(span[:])
    return merged


def _resolve_adaptive_granularity(
    grid_m: np.ndarray,
    grid_elev: np.ndarray,
    params: Dict[str, float],
) -> Tuple[float, float, float]:
    """Choose (eff_prominence, eff_min_gain, eff_min_dist) adapted to activity profile & slope.

    - Steep hill-repeat workouts (repeated 15-60 m climbs, small elevation span <= 250 m,
      high total_D+/span ratio >= 2.2): uses fine prominence (12-25 m) and short min_dist
      so every 20-30 m interval climb is cleanly split.
    - Mountain / endurance outings: scales prominence to ~10% of elevation span (clamped
      to [prominence_m, prom_max_m]) so minor undulations inside big climbs or big descents
      are merged symmetrically while major cols stay intact.
    """
    prom_min = float(params["prominence_m"])
    prom_max = float(params.get("prom_max_m", 120.0))
    prom_frac = float(params.get("prom_frac", 0.10))
    min_gain = float(params["min_gain_m"])
    min_dist = float(params["min_dist_m"])
    trim_grade = float(params.get("trim_grade", 0.04))

    span = float(np.max(grid_elev) - np.min(grid_elev)) if len(grid_elev) else 0.0
    diffs = np.diff(grid_elev)
    total_up = float(diffs[diffs > 0.0].sum()) if len(diffs) else 0.0

    # Detect steep oscillatory hill-repeat workouts
    if 15.0 <= span <= 250.0 and (total_up / max(span, 1.0)) >= 2.2:
        fine_pks, fine_props = find_peaks(grid_elev, prominence=15.0)
        if len(fine_pks) >= 3:
            proms = np.asarray(fine_props["prominences"], dtype=float)
            med_p = float(np.median(proms))
            # Check that repeated hills are actually steep (slope-aware)
            steep_count = 0
            for pk, lb in zip(fine_pks, fine_props["left_bases"]):
                dd = float(grid_m[pk] - grid_m[lb])
                de = float(grid_elev[pk] - grid_elev[lb])
                if dd > 0.0 and (de / dd) >= max(trim_grade, 0.05):
                    steep_count += 1
            if steep_count >= 3 and med_p >= 15.0 and med_p <= 80.0:
                eff_prom = float(np.clip(0.55 * med_p, 12.0, 25.0))
                eff_min_gain = min(min_gain, eff_prom * 0.85)
                eff_min_dist = min(min_dist, 40.0)
                return eff_prom, eff_min_gain, eff_min_dist

    # Scale-invariant macro prominence for mountain / endurance outings
    eff_prom = float(np.clip(prom_frac * span, prom_min, prom_max))
    if span < prom_min * 1.5 and total_up >= min_gain:
        eff_prom = max(8.0, 0.35 * span)
    eff_min_gain = min(min_gain, eff_prom * 0.85)
    return eff_prom, eff_min_gain, min_dist


def _merge_symmetric_spans(
    grid_m: np.ndarray,
    grid_elev: np.ndarray,
    critical_idx: list[int],
    *,
    eff_prominence: float,
) -> list[Tuple[int, int, bool]]:
    """Build macro climb/descent spans and symmetrically merge minor counter-moves.

    Both small dips inside big climbs AND small bumps inside big descents
    (< eff_prominence and <= 45% of the flanking macro segment) are merged
    into the surrounding climb or descent.
    """
    spans: list[list[Any]] = []
    for ci in range(len(critical_idx) - 1):
        i0 = critical_idx[ci]
        i1 = critical_idx[ci + 1]
        if i1 <= i0:
            continue
        de = float(grid_elev[i1] - grid_elev[i0])
        if abs(de) < 1e-6:
            continue
        spans.append([i0, i1, de > 0.0])

    spans = _merge_same_sign_spans(spans)

    changed = True
    while changed and len(spans) >= 3:
        changed = False
        i = 0
        out: list[list[Any]] = []
        while i < len(spans):
            if (
                i + 2 < len(spans)
                and spans[i][2] == spans[i + 2][2]
                and spans[i][2] != spans[i + 1][2]
            ):
                a0, a1, direction = spans[i]
                b0, b1, _ = spans[i + 1]
                c0, c1, _ = spans[i + 2]
                a_mag = abs(float(grid_elev[a1] - grid_elev[a0]))
                b_mag = abs(float(grid_elev[b1] - grid_elev[b0]))
                c_mag = abs(float(grid_elev[c1] - grid_elev[c0]))
                if b_mag < eff_prominence and b_mag <= 0.45 * max(a_mag, c_mag):
                    out.append([a0, c1, direction])
                    i += 3
                    changed = True
                    continue
            out.append(spans[i])
            i += 1
        spans = _merge_same_sign_spans(out)

    return [(int(s[0]), int(s[1]), bool(s[2])) for s in spans]


def _trim_macro_segment_bounds(
    grid_m: np.ndarray,
    grid_elev: np.ndarray,
    i0: int,
    i1: int,
    *,
    is_climb: bool,
    trim_grade: float,
    grade_window_m: float,
    min_gain_m: float,
    min_dist_m: float,
    max_loss_frac: float = 0.02,
) -> Tuple[int, int]:
    """Step-budgeted grade-threshold edge trimming for a macro span [i0, i1].

    Advances the start and pulls back the end past flat approaches/plateaus
    (local grade < trim_grade) while enforcing a strict cumulative D+/D- loss
    budget (<= max_loss_frac of segment gain). Unlike all-or-nothing aborting,
    stopping at the exact budget boundary strips 100% of dead-flat approaches
    while guaranteeing >= 98% vertical gain retention.
    """
    if i1 - i0 <= 2 or trim_grade <= 0.0:
        return i0, i1
    step = float(grid_m[1] - grid_m[0]) if len(grid_m) > 1 else _GRID_STEP_M
    w = max(1, int(round(grade_window_m / max(step, 1.0))))
    seg_diffs = np.diff(grid_elev[i0 : i1 + 1])
    orig_cum = (
        float(seg_diffs[seg_diffs > 0.0].sum())
        if is_climb
        else float((-seg_diffs[seg_diffs < 0.0]).sum())
    )
    orig_net = abs(float(grid_elev[i1] - grid_elev[i0]))
    orig_mag = max(orig_cum, orig_net)
    if orig_mag < min_gain_m:
        return i0, i1

    budget = max(0.5, orig_mag * max_loss_frac)
    start_budget = budget * 0.6

    t0 = i0
    t1 = i1

    # Advance start inward past flat leading approach within budget
    lost_start = 0.0
    while t0 < t1 - 1:
        hi = min(t0 + w, t1)
        dd = float(grid_m[hi] - grid_m[t0])
        de = float(grid_elev[hi] - grid_elev[t0])
        g = de / dd if dd > 0.0 else 0.0
        if (is_climb and g >= trim_grade) or ((not is_climb) and g <= -trim_grade):
            break
        step_de = float(grid_elev[t0 + 1] - grid_elev[t0])
        step_loss = max(0.0, step_de) if is_climb else max(0.0, -step_de)
        if lost_start + step_loss > start_budget:
            break
        lost_start += step_loss
        t0 += 1

    # Pull end inward past flat trailing plateau/runout within remaining budget
    rem_budget = max(0.0, budget - lost_start)
    lost_end = 0.0
    while t1 > t0 + 1:
        lo = max(t1 - w, t0)
        dd = float(grid_m[t1] - grid_m[lo])
        de = float(grid_elev[t1] - grid_elev[lo])
        g = de / dd if dd > 0.0 else 0.0
        if (is_climb and g >= trim_grade) or ((not is_climb) and g <= -trim_grade):
            break
        step_de = float(grid_elev[t1] - grid_elev[t1 - 1])
        step_loss = max(0.0, step_de) if is_climb else max(0.0, -step_de)
        if lost_end + step_loss > rem_budget:
            break
        lost_end += step_loss
        t1 -= 1

    if t1 <= t0 or float(grid_m[t1] - grid_m[t0]) < min_dist_m:
        return i0, i1
    return t0, t1


def _distance_to_orig_bounds(cum_dist_m: np.ndarray, target_dist_m: float) -> Tuple[int, int]:
    """Map a target distance on the 10 m grid to (entry_idx, exit_idx) in raw data."""
    tol = _GRID_STEP_M * 0.6
    idxs = np.flatnonzero(np.abs(cum_dist_m - target_dist_m) <= tol)
    if len(idxs) == 0:
        nearest = int(np.argmin(np.abs(cum_dist_m - target_dist_m)))
        return nearest, nearest
    return int(idxs[0]), int(idxs[-1])


def smooth_elevation(df: pd.DataFrame, dt_sec: np.ndarray, sport: str) -> np.ndarray:
    """Use the same barometric filter for segmentation and power records."""
    params = SPORT_CLIMB_PARAMS.get(sport, SPORT_CLIMB_PARAMS["TRAIL_RUN"])
    # --- Elevation: spike filter + centered rolling median ---
    elev_raw = pd.to_numeric(df["elevationM"], errors="coerce").to_numpy(dtype=float)
    elev_raw = pd.Series(elev_raw).interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)
    elev_clean = _filter_barometric_spikes(elev_raw)

    # Rolling median window in samples from smooth_s and median dt
    pos_dt = dt_sec[dt_sec > 0]
    median_dt = float(np.median(pos_dt)) if len(pos_dt) else 1.0
    smooth_window = max(3, int(round(float(params["smooth_s"]) / max(median_dt, 0.5))))
    if smooth_window % 2 == 0:
        smooth_window += 1
    return (
        pd.Series(elev_clean).rolling(window=smooth_window, min_periods=1, center=True).median().to_numpy(dtype=float)
    )


def compute_cumulative_distance_km(ts_df: pd.DataFrame) -> np.ndarray:
    """Compute monotonic cumulative distance in km from cumulated_distance, GPS, or pace."""
    if ts_df is None or ts_df.empty:
        return np.array([], dtype=float)
    if "cumulated_distance" in ts_df.columns:
        dist = pd.to_numeric(ts_df["cumulated_distance"], errors="coerce").ffill().fillna(0.0).to_numpy(dtype=float)
        return np.maximum.accumulate(np.clip(dist, 0.0, None))
    if "timestamp" in ts_df.columns:
        ts = pd.to_datetime(ts_df["timestamp"], errors="coerce", utc=True)
        dt_sec = ts.diff().dt.total_seconds().to_numpy(dtype=float)
        dt_sec = np.where(np.isfinite(dt_sec), np.clip(dt_sec, 0.0, 300.0), 0.0)
        pos = dt_sec[dt_sec > 0]
        fill_dt = float(np.median(pos)) if len(pos) else 1.0
        dt_sec = np.where(dt_sec <= 0, fill_dt, dt_sec)
        dt_sec[0] = 0.0
    else:
        dt_sec = np.ones(len(ts_df), dtype=float)
        dt_sec[0] = 0.0
    return np.cumsum(_compute_step_distances_m(ts_df, dt_sec)) / 1000.0


def partition_route_segments(
    cum_dist_km: np.ndarray,
    elev_m: np.ndarray,
    *,
    sport: str = "TRAIL_RUN",
    aid_stations_km: Sequence[float] = (),
    min_flat_gap_km: float = 0.15,
) -> list[Dict[str, Any]]:
    """Time-invariant contiguous route partitioning for GPX & Race Pacing.

    Uses the exact same activity-adaptive prominence, symmetric macro-merge, and
    step-budgeted grade-threshold edge trimming as ``segment_climbs_and_descents``,
    then fills any trimmed flat approaches/valleys as ``flat`` segments and applies
    aid-station splits so ``[0.0 .. total_km]`` is partitioned contiguously.
    """
    params = SPORT_CLIMB_PARAMS.get(sport, SPORT_CLIMB_PARAMS["TRAIL_RUN"])
    dist_arr = np.asarray(cum_dist_km, dtype=float)
    elev_arr = np.asarray(elev_m, dtype=float)
    if len(dist_arr) < 2 or len(elev_arr) != len(dist_arr):
        return []
    valid = np.isfinite(dist_arr) & np.isfinite(elev_arr)
    if valid.sum() < 2:
        return []
    dist_arr = dist_arr[valid]
    elev_arr = elev_arr[valid]
    dist_m = np.maximum.accumulate(np.clip(dist_arr - float(dist_arr[0]), 0.0, None) * 1000.0)
    total_m = float(dist_m[-1])
    if total_m <= 0.0:
        return []

    elev_clean = _filter_barometric_spikes(elev_arr)
    grid_m, gridded = _resample_to_distance_grid(dist_m, {"elev": elev_clean})
    n_grid = len(grid_m)
    if n_grid < 2:
        return []

    # Spatial-scale median smoothing on the uniform 10 m grid (~50 m foot/skimo, ~70 m ride)
    spatial_win = 7 if sport == "RIDE" else 5
    grid_elev = (
        pd.Series(gridded["elev"])
        .rolling(window=min(spatial_win, n_grid), min_periods=1, center=True)
        .median()
        .to_numpy(dtype=float)
    )

    # Stage 1: Activity-adaptive prominence
    eff_prominence, min_gain_m, min_dist_m = _resolve_adaptive_granularity(grid_m, grid_elev, params)
    summits, _ = find_peaks(grid_elev, prominence=eff_prominence)
    valleys, _ = find_peaks(-grid_elev, prominence=eff_prominence)
    critical_idx = sorted(set([0, n_grid - 1, *summits.tolist(), *valleys.tolist()]))

    # Stage 2: Symmetric macro-merge
    macro_spans = _merge_symmetric_spans(grid_m, grid_elev, critical_idx, eff_prominence=eff_prominence)

    # Stage 3: Step-budgeted edge trimming for climb/descent core spans
    trim_grade = float(params.get("trim_grade", 0.04))
    grade_window_m = float(params.get("grade_window_m", 100.0))
    trim_max_loss_frac = float(params.get("trim_max_loss_frac", 0.03))
    core_spans: list[Tuple[int, int, str]] = []
    for raw_i0, raw_i1, is_climb in macro_spans:
        if raw_i1 <= raw_i0:
            continue
        raw_dd = float(grid_m[raw_i1] - grid_m[raw_i0])
        raw_diffs = np.diff(grid_elev[raw_i0 : raw_i1 + 1])
        raw_cum = (
            float(raw_diffs[raw_diffs > 0.0].sum())
            if is_climb
            else float((-raw_diffs[raw_diffs < 0.0]).sum())
        )
        raw_mag = max(abs(float(grid_elev[raw_i1] - grid_elev[raw_i0])), raw_cum)
        if raw_mag < min_gain_m or raw_dd < min_dist_m:
            continue
        t0, t1 = _trim_macro_segment_bounds(
            grid_m,
            grid_elev,
            raw_i0,
            raw_i1,
            is_climb=is_climb,
            trim_grade=trim_grade,
            grade_window_m=grade_window_m,
            min_gain_m=min_gain_m,
            min_dist_m=min_dist_m,
            max_loss_frac=trim_max_loss_frac,
        )
        if t1 > t0:
            core_spans.append((t0, t1, "climb" if is_climb else "descent"))

    # Stage 4: Build contiguous partition [0 .. n_grid - 1], turning real gaps into 'flat'
    min_gap_m = max(10.0, float(min_flat_gap_km) * 1000.0)
    partition: list[list[Any]] = []
    if not core_spans:
        partition.append([0, n_grid - 1, "flat", False])
    else:
        cursor = 0
        for s0, s1, trend in core_spans:
            if s0 < cursor:
                s0 = cursor
            if s1 <= s0:
                continue
            gap_m = float(grid_m[s0] - grid_m[cursor])
            if gap_m >= min_gap_m:
                partition.append([cursor, s0, "flat", False])
            elif partition:
                partition[-1][1] = s0
            else:
                s0 = 0
            partition.append([s0, s1, trend, False])
            cursor = s1
        tail_gap_m = float(grid_m[n_grid - 1] - grid_m[cursor])
        if tail_gap_m >= min_gap_m:
            partition.append([cursor, n_grid - 1, "flat", False])
        elif partition:
            partition[-1][1] = n_grid - 1
        else:
            partition.append([0, n_grid - 1, "flat", False])

    # Stage 5: Apply aid-station splits cleanly without creating micro-slivers
    total_km = total_m / 1000.0
    clean_aids = sorted({float(a) for a in aid_stations_km if 0.025 < float(a) < total_km - 0.025})
    for aid_km in clean_aids:
        aid_m = aid_km * 1000.0
        aid_idx = int(np.argmin(np.abs(grid_m - aid_m)))
        new_part: list[list[Any]] = []
        for s0, s1, trend, is_aid in partition:
            start_km_s = float(grid_m[s0]) / 1000.0
            end_km_s = float(grid_m[s1]) / 1000.0
            if abs(start_km_s - aid_km) <= 0.025 or abs(end_km_s - aid_km) <= 0.025:
                new_part.append([s0, s1, trend, True])
            elif s0 < aid_idx < s1:
                new_part.append([s0, aid_idx, trend, True])
                new_part.append([aid_idx, s1, trend, True])
            else:
                new_part.append([s0, s1, trend, is_aid])
        partition = new_part

    # Stage 6: Compute exact smoothed per-segment metrics
    results: list[Dict[str, Any]] = []
    for idx, (s0, s1, trend, is_aid) in enumerate(partition):
        if s1 <= s0:
            continue
        start_km_s = float(grid_m[s0]) / 1000.0
        end_km_s = float(grid_m[s1]) / 1000.0
        dist_km_s = max(0.0, end_km_s - start_km_s)
        seg_diffs = np.diff(grid_elev[s0 : s1 + 1])
        elev_gain = float(seg_diffs[seg_diffs > 0.0].sum())
        elev_loss = float((-seg_diffs[seg_diffs < 0.0]).sum())
        net_delta = float(grid_elev[s1] - grid_elev[s0])
        avg_grade = net_delta / (dist_km_s * 1000.0) if dist_km_s > 0.0 else 0.0
        results.append(
            {
                "segmentId": idx,
                "trend": trend,
                "startKm": round(start_km_s, 4),
                "endKm": round(end_km_s, 4),
                "distanceKm": round(dist_km_s, 4),
                "elevGainM": round(elev_gain, 1),
                "elevLossM": round(elev_loss, 1),
                "avgGrade": round(avg_grade, 4),
                "isAidSplit": bool(is_aid),
            }
        )
    return results


def segment_climbs_and_descents(
    ts_df: pd.DataFrame,
    *,
    sport: str,
    hr_rest: float = 55.0,
    hr_max: float = 195.0,
    activity_id: str = "",
) -> pd.DataFrame:
    """Segment raw timeseries into climbs & descents with vertical performance metrics.

    Reads RAW timeseries columns (timestamp, lat, lon, elevationM, hr, paceKmh),
    computes cumulative distance (Haversine with GPS jump filter, fallback paceKmh*dt),
    filters barometric spikes, smooths elevation (centered rolling median), resamples
    to a uniform 10 m grid, detects summits/valleys via scipy find_peaks (prominence),
    and computes per-segment metrics.
    """
    params = SPORT_CLIMB_PARAMS.get(sport, SPORT_CLIMB_PARAMS["TRAIL_RUN"])
    if ts_df is None or ts_df.empty or "elevationM" not in ts_df.columns:
        return _empty_segments(activity_id, sport)

    df = ts_df.copy()
    # --- Timestamps & dt ---
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        df = df.sort_values("timestamp", na_position="last").reset_index(drop=True)
        dt_sec = df["timestamp"].diff().dt.total_seconds().to_numpy(dtype=float)
        dt_sec = np.where(np.isfinite(dt_sec), dt_sec, 0.0)
        dt_sec = np.clip(dt_sec, 0.0, 300.0)
        dt_sec[0] = 0.0
        # Fill zero/NaN dt with median positive dt
        pos_dt = dt_sec[dt_sec > 0]
        fill_dt = float(np.median(pos_dt)) if len(pos_dt) else 1.0
        dt_sec = np.where(dt_sec <= 0, fill_dt, dt_sec)
        dt_sec[0] = 0.0
    else:
        dt_sec = np.ones(len(df), dtype=float)
        dt_sec[0] = 0.0

    n = len(df)
    if n < 4:
        return _empty_segments(activity_id, sport)

    # --- Distance ---
    step_m = _compute_step_distances_m(df, dt_sec)
    cum_dist_m = np.cumsum(step_m)
    total_dist_m = float(cum_dist_m[-1])
    if total_dist_m < float(params["min_dist_m"]):
        return _empty_segments(activity_id, sport)

    elev_smooth = smooth_elevation(df, dt_sec, sport)

    # --- Auxiliary series ---
    hr_arr = (
        pd.to_numeric(df["hr"], errors="coerce").to_numpy(dtype=float)
        if "hr" in df.columns
        else np.full(n, np.nan)
    )
    pace_arr = (
        pd.to_numeric(df["paceKmh"], errors="coerce").to_numpy(dtype=float)
        if "paceKmh" in df.columns
        else np.full(n, np.nan)
    )
    # Step speed from distance (for pause detection fallback)
    with np.errstate(divide="ignore", invalid="ignore"):
        step_speed_kmh = np.where(dt_sec > 0, step_m / dt_sec * 3.6, 0.0)
    step_speed_kmh[~np.isfinite(step_speed_kmh)] = 0.0
    # Prefer paceKmh when available, else step speed
    speed_for_pause = np.where(np.isfinite(pace_arr) & (pace_arr > 0), pace_arr, step_speed_kmh)

    # --- Resample to uniform distance grid (for peak detection only) ---
    grid_m, gridded = _resample_to_distance_grid(
        cum_dist_m,
        {"elev": elev_smooth},
    )
    grid_elev = gridded["elev"]

    if len(grid_m) < 4:
        return _empty_segments(activity_id, sport)

    # --- Stage 1: Activity-adaptive peak/valley detection (+elev summits, -elev valleys) ---
    eff_prominence, min_gain_m, min_dist_m = _resolve_adaptive_granularity(grid_m, grid_elev, params)
    summits, _ = find_peaks(grid_elev, prominence=eff_prominence)
    valleys, _ = find_peaks(-grid_elev, prominence=eff_prominence)

    critical_idx = sorted(set([0, len(grid_m) - 1, *summits.tolist(), *valleys.tolist()]))
    if len(critical_idx) < 2:
        return _empty_segments(activity_id, sport)

    # --- Stage 2: Symmetric macro-merge of minor dips/bumps ---
    pause_kmh = float(params["pause_kmh"])
    trim_grade = float(params.get("trim_grade", 0.0))
    grade_window_m = float(params.get("grade_window_m", 100.0))
    trim_max_loss_frac = float(params.get("trim_max_loss_frac", 0.03))
    max_grade = float(params["max_grade"])
    vam_low = float(params["vam_low"])
    vam_high = float(params["vam_high"])
    hr_range = max(hr_max - hr_rest, 1.0)

    macro_spans = _merge_symmetric_spans(
        grid_m,
        grid_elev,
        critical_idx,
        eff_prominence=eff_prominence,
    )

    rows: list[Dict[str, Any]] = []
    segment_id = 0
    for raw_i0, raw_i1, is_climb in macro_spans:
        if raw_i1 <= raw_i0:
            continue

        raw_dist_m = float(grid_m[raw_i1] - grid_m[raw_i0])
        raw_elev_delta = float(grid_elev[raw_i1] - grid_elev[raw_i0])
        raw_diffs = np.diff(grid_elev[raw_i0 : raw_i1 + 1])
        raw_cum = (
            float(raw_diffs[raw_diffs > 0.0].sum())
            if is_climb
            else float((-raw_diffs[raw_diffs < 0.0]).sum())
        )
        raw_mag = max(abs(raw_elev_delta), raw_cum)

        # Initial macro filter before trimming
        if raw_mag < min_gain_m or raw_dist_m < min_dist_m:
            continue

        # Stage 3: Step-budgeted edge trimming (sharp slope/VAM, >= 97% D+ retention)
        i0, i1 = _trim_macro_segment_bounds(
            grid_m,
            grid_elev,
            raw_i0,
            raw_i1,
            is_climb=is_climb,
            trim_grade=trim_grade,
            grade_window_m=grade_window_m,
            min_gain_m=min_gain_m,
            min_dist_m=min_dist_m,
            max_loss_frac=trim_max_loss_frac,
        )

        seg_dist_m = float(grid_m[i1] - grid_m[i0])
        seg_elev_delta = float(grid_elev[i1] - grid_elev[i0])
        # Exact cumulative smoothed D+ AND D- inside each trimmed macro segment
        # so absorbed minor bumps in a descent (or dips in a climb) preserve total D+/D-.
        seg_grid_diffs = np.diff(grid_elev[i0 : i1 + 1])
        cum_gain = float(seg_grid_diffs[seg_grid_diffs > 0.0].sum())
        cum_loss = float((-seg_grid_diffs[seg_grid_diffs < 0.0]).sum())

        elev_gain = max(max(0.0, seg_elev_delta), cum_gain) if is_climb else cum_gain
        elev_loss = max(max(0.0, -seg_elev_delta), cum_loss) if not is_climb else cum_loss
        abs_elev_change = elev_gain if is_climb else elev_loss

        if abs_elev_change < min_gain_m or seg_dist_m < min_dist_m:
            continue

        # Original data slice for this segment.
        # START: if untrimmed (i0 == raw_i0), use exit_idx to skip any summit
        #        transition pause before descending; if trimmed inward, use entry_idx.
        # END:   if untrimmed (i1 == raw_i1), use exit_idx to include any summit
        #        transition pause in elapsedSec (excluded from movingSec); if trimmed
        #        inward past a flat plateau, use entry_idx so trailing pauses stay out.
        start_entry, start_exit = _distance_to_orig_bounds(cum_dist_m, float(grid_m[i0]))
        end_entry, end_exit = _distance_to_orig_bounds(cum_dist_m, float(grid_m[i1]))
        orig_start = start_exit if i0 == raw_i0 else start_entry
        orig_end = end_exit if i1 == raw_i1 else end_entry
        if orig_end <= orig_start:
            orig_end = min(orig_start + 1, n - 1)

        seg_dt = dt_sec[orig_start : orig_end + 1]
        seg_speed = speed_for_pause[orig_start : orig_end + 1]
        seg_hr = hr_arr[orig_start : orig_end + 1]
        seg_elev_orig = elev_smooth[orig_start : orig_end + 1]
        seg_dist_orig = cum_dist_m[orig_start : orig_end + 1]

        elapsed_sec = float(seg_dt.sum())
        moving_mask = seg_speed > pause_kmh
        moving_sec = float(seg_dt[moving_mask].sum())
        pause_sec = max(0.0, elapsed_sec - moving_sec)

        segment_id += 1
        segment_type = "climb" if is_climb else "descent"
        dist_km = seg_dist_m / 1000.0

        # VAM metrics
        moving_h = moving_sec / 3600.0 if moving_sec > 0 else np.nan
        elapsed_h = elapsed_sec / 3600.0 if elapsed_sec > 0 else np.nan
        if is_climb:
            vam_mov = elev_gain / moving_h if moving_h and moving_h > 0 else 0.0
            vam_ela = elev_gain / elapsed_h if elapsed_h and elapsed_h > 0 else 0.0
            desc_mov = 0.0
            desc_ela = 0.0
        else:
            vam_mov = 0.0
            vam_ela = 0.0
            desc_mov = elev_loss / moving_h if moving_h and moving_h > 0 else 0.0
            desc_ela = elev_loss / elapsed_h if elapsed_h and elapsed_h > 0 else 0.0

        # Grade
        avg_grade = seg_elev_delta / seg_dist_m if seg_dist_m > 0 else 0.0
        # Max grade from original elevation deltas
        orig_de = np.diff(seg_elev_orig)
        orig_dd = np.diff(seg_dist_orig)
        with np.errstate(divide="ignore", invalid="ignore"):
            orig_grades = np.where(orig_dd > 0, orig_de / orig_dd, 0.0)
        orig_grades = orig_grades[np.isfinite(orig_grades)]
        max_grade_seg = float(np.max(np.abs(orig_grades))) if len(orig_grades) else abs(avg_grade)

        # Speed
        avg_speed_kmh = dist_km / moving_h if moving_h and moving_h > 0 else 0.0

        # Minetti speed-equivalent: flat-equivalent speed from cost ratio
        minetti_clamped_grade = max(-0.45, min(0.45, avg_grade))
        cost_ratio = minetti_running_cost(minetti_clamped_grade) / minetti_running_cost(0.0)
        speed_eq_kmh = avg_speed_kmh / max(cost_ratio, 0.1) if cost_ratio > 0 else avg_speed_kmh

        # HR metrics (time-weighted over original samples)
        valid_hr_mask = np.isfinite(seg_hr)
        if valid_hr_mask.any():
            hr_weights = seg_dt[valid_hr_mask]
            hr_values = seg_hr[valid_hr_mask]
            if hr_weights.sum() > 0:
                mean_hr = float(np.average(hr_values, weights=hr_weights))
            else:
                mean_hr = float(np.mean(hr_values))
            max_hr_seg = float(np.max(hr_values))
        else:
            mean_hr = np.nan
            max_hr_seg = np.nan
        mean_hrr = (mean_hr - hr_rest) / hr_range if np.isfinite(mean_hr) else np.nan
        if np.isfinite(mean_hrr):
            mean_hrr = float(np.clip(mean_hrr, 0.0, 1.2))

        # Vertical cardiac efficiency: m+/h per %HRR (climbs only, HRR > 0.15)
        vce = np.nan
        if is_climb and np.isfinite(mean_hrr) and mean_hrr > 0.15 and vam_mov > 0:
            vce = vam_mov / (mean_hrr * 100.0)

        # Cycling W/kg estimate (Ferrari/Coggan): W/kg = VAM / (200 + 10 * grade%)
        w_kg = np.nan
        if sport == "RIDE" and is_climb and vam_mov > 0:
            grade_pct = avg_grade * 100.0
            denom = 200.0 + 10.0 * grade_pct
            if denom > 0:
                w_kg = vam_mov / denom

        # Walk territory (Giovanelli 2016): grade >= 28% for trail/hike
        is_walk = bool(
            sport in ("TRAIL_RUN", "HIKE") and is_climb and avg_grade >= _WALK_TERRITORY_GRADE
        )

        # Anomaly detection
        reasons: list[str] = []
        if is_climb and vam_mov > 0 and (vam_mov < vam_low or vam_mov > vam_high):
            reasons.append("vam_anomaly")
        if abs(avg_grade) > max_grade:
            reasons.append("grade_outlier")
        if np.isfinite(mean_hr) and (mean_hr < 40.0 or mean_hr > 230.0):
            reasons.append("hr_anomaly")
        elif np.isfinite(mean_hrr) and (mean_hrr > 1.1 or mean_hrr < -0.05):
            reasons.append("hr_anomaly")
        if elapsed_sec > 0 and pause_sec / elapsed_sec > 0.5:
            reasons.append("pause_dominated")
        is_anomaly = len(reasons) > 0

        rows.append(
            {
                "activityId": str(activity_id),
                "segmentId": segment_id,
                "segmentType": segment_type,
                "startKm": round(float(grid_m[i0]) / 1000.0, 4),
                "endKm": round(float(grid_m[i1]) / 1000.0, 4),
                "distanceKm": round(dist_km, 4),
                "elevGainM": round(elev_gain, 1),
                "elevLossM": round(elev_loss, 1),
                "startAltM": round(float(grid_elev[i0]), 1),
                "endAltM": round(float(grid_elev[i1]), 1),
                "elapsedSec": round(elapsed_sec, 1),
                "movingSec": round(moving_sec, 1),
                "pauseSec": round(pause_sec, 1),
                "vamMovMh": round(vam_mov, 1),
                "vamElaMh": round(vam_ela, 1),
                "descentMovMh": round(desc_mov, 1),
                "descentElaMh": round(desc_ela, 1),
                "avgGrade": round(avg_grade, 4),
                "maxGrade": round(max_grade_seg, 4),
                "avgSpeedKmh": round(avg_speed_kmh, 2),
                "speedEqKmh": round(speed_eq_kmh, 2),
                "meanHr": round(mean_hr, 1) if np.isfinite(mean_hr) else np.nan,
                "maxHr": round(max_hr_seg, 1) if np.isfinite(max_hr_seg) else np.nan,
                "meanHrr": round(mean_hrr, 4) if np.isfinite(mean_hrr) else np.nan,
                "vceMhPerPctHrr": round(vce, 2) if np.isfinite(vce) else np.nan,
                "wKgEst": round(w_kg, 2) if np.isfinite(w_kg) else np.nan,
                "isWalkTerritory": is_walk,
                "isAnomaly": is_anomaly,
                "anomalyReasons": ",".join(reasons),
                "sport": sport,
            }
        )

    if not rows:
        return _empty_segments(activity_id, sport)
    result = pd.DataFrame(rows)
    # Ensure column ordering matches SEGMENT_COLUMNS
    for col in SEGMENT_COLUMNS:
        if col not in result.columns:
            result[col] = np.nan
    return result[list(SEGMENT_COLUMNS)]


def _plausible_vam_range(sport: str) -> Tuple[float, float]:
    if sport == "FOOT_UPHILL":
        return (
            min(float(SPORT_CLIMB_PARAMS["TRAIL_RUN"]["vam_low"]), float(SPORT_CLIMB_PARAMS["HIKE"]["vam_low"])),
            max(float(SPORT_CLIMB_PARAMS["TRAIL_RUN"]["vam_high"]), float(SPORT_CLIMB_PARAMS["HIKE"]["vam_high"])),
        )
    params = SPORT_CLIMB_PARAMS.get(sport, SPORT_CLIMB_PARAMS["TRAIL_RUN"])
    return float(params["vam_low"]), float(params["vam_high"])


def estimate_uphill_vma(
    climbs_df: pd.DataFrame,
    *,
    sport: str,
    distance_eq_factor: float = 0.01,
    exclude_anomalies: bool = False,
) -> Dict[str, Any]:
    """Estimate sport- or discipline-group uphill VMA (m+/h AND km/h-eq) from segmented climbs.

    Supports both single canonical sports and discipline groups (e.g. ``FOOT_UPHILL``
    pooling ``TRAIL_RUN`` + ``HIKE``, while ``RIDE`` and ``BACKCOUNTRY_SKI`` stay separate).
    By default, auto-flagged anomalies are kept (``exclude_anomalies=False``) so the user
    reviews and excludes them manually; manual exclusions (``isExcluded``) are always honored.

    Three confidence methods:
    1. HIGH: duration-binned max VAM at %HRR >= 0.80 + power-law VAM(T)=a*T^b at T=6min
       (requires >= 3 high-HRR climbs spanning >= 2 duration bins).
    2. MEDIUM: threshold-anchored climbs (%HRR >= 0.78, 3-25 min) max VAM scaled to 90% HRR.
    3. LOW: median top-quartile vceMhPerPctHrr x 88% HRR (fallback for skimo/hike
       where athlete rarely exceeds 0.78 HRR).

    Returns dict with sport, vma_group, vma_group_label, vma_mh, vma_kmh_eq,
    best_vam_mh, best_speed_eq_kmh, median_vce, sample_count, high_hrr_count,
    confidence, method.
    """
    vam_low, vam_high = _plausible_vam_range(sport)
    asc_factor = ASC_FACTOR_BY_SPORT.get(sport, distance_eq_factor)
    group_key = vma_group_for_sport(sport)
    group_label = vma_group_label(group_key)

    empty_result: Dict[str, Any] = {
        "sport": sport,
        "vma_group": group_key,
        "vma_group_label": group_label,
        "vma_mh": np.nan,
        "vma_kmh_eq": np.nan,
        "best_vam_mh": np.nan,
        "best_speed_eq_kmh": np.nan,
        "median_vce": np.nan,
        "sample_count": 0,
        "high_hrr_count": 0,
        "confidence": "none",
        "method": "insufficient_data",
    }
    if climbs_df is None or climbs_df.empty:
        return empty_result

    df = climbs_df.copy()
    # Filter valid climb segments (auto-anomalies kept by default unless exclude_anomalies=True)
    if "segmentType" in df.columns:
        df = df[df["segmentType"] == "climb"]
    if exclude_anomalies and "isAnomaly" in df.columns:
        df = df[~df["isAnomaly"].astype(bool)]
    if "isExcluded" in df.columns:
        df = df[~df["isExcluded"].astype(bool)]
    moving = pd.to_numeric(df.get("movingSec"), errors="coerce")
    gain = pd.to_numeric(df.get("elevGainM"), errors="coerce")
    df = df[(moving >= _MINMovingSec_FOR_VMA) & (gain >= _MIN_GAIN_FOR_VMA)]
    if df.empty:
        return empty_result

    df["_vam"] = pd.to_numeric(df.get("vamMovMh"), errors="coerce")
    df["_hrr"] = pd.to_numeric(df.get("meanHrr"), errors="coerce")
    df["_vce"] = pd.to_numeric(df.get("vceMhPerPctHrr"), errors="coerce")
    df["_dur_min"] = pd.to_numeric(df.get("movingSec"), errors="coerce") / 60.0
    df["_speed_eq"] = pd.to_numeric(df.get("speedEqKmh"), errors="coerce")
    df = df[df["_vam"].notna() & (df["_vam"] > 0)]
    if df.empty:
        return empty_result

    sample_count = int(len(df))
    best_vam_mh = float(df["_vam"].max())
    best_idx = df["_vam"].idxmax()
    best_speed_eq = float(df.loc[best_idx, "_speed_eq"]) if np.isfinite(df.loc[best_idx, "_speed_eq"]) else np.nan

    valid_vce = df["_vce"].dropna()
    median_vce = float(valid_vce.median()) if len(valid_vce) else np.nan
    # Top-quartile VCE (most efficient climbs)
    top_q_vce = float(valid_vce.quantile(0.75)) if len(valid_vce) >= 4 else median_vce

    high_hrr = df[df["_hrr"] >= 0.80]
    high_hrr_count = int(len(high_hrr))

    vma_mh = np.nan
    confidence = "none"
    method = "insufficient_data"

    # --- Method 1 (HIGH): power-law on duration-binned max VAM at HRR >= 0.80 ---
    if high_hrr_count >= 3:
        bin_maxes: list[Tuple[float, float]] = []  # (bin_center_min, max_vam)
        for lo, hi in _VMA_DURATION_BINS_MIN:
            mask = (high_hrr["_dur_min"] >= lo) & (high_hrr["_dur_min"] < hi)
            if mask.any():
                bin_center = (lo + hi) / 2.0
                bin_maxes.append((bin_center, float(high_hrr.loc[mask, "_vam"].max())))
        if len(bin_maxes) >= 2:
            # Power-law fit: VAM(T) = a * T^b  =>  log(VAM) = log(a) + b*log(T)
            x = np.log([b[0] for b in bin_maxes])
            y = np.log([b[1] for b in bin_maxes])
            if len(x) >= 2:
                b_coef, log_a = np.polyfit(x, y, 1)
                a_coef = math.exp(log_a)
                # Evaluate at reference duration (6 min), clamp to plausible range
                vma_at_ref = a_coef * (_VMA_REF_DURATION_MIN**b_coef)
                vma_mh = float(np.clip(vma_at_ref, vam_low, vam_high))
                confidence = "high"
                method = "power_law_duration_bins"

    # --- Method 2 (MEDIUM): threshold-anchored max VAM scaled to 90% HRR ---
    if not np.isfinite(vma_mh):
        threshold_mask = (df["_hrr"] >= 0.78) & (df["_dur_min"] >= 3.0) & (df["_dur_min"] <= 25.0)
        threshold_climbs = df[threshold_mask]
        if len(threshold_climbs) >= 1:
            best_thresh = threshold_climbs.loc[threshold_climbs["_vam"].idxmax()]
            best_thresh_vam = float(best_thresh["_vam"])
            best_thresh_hrr = float(best_thresh["_hrr"])
            if best_thresh_hrr > 0:
                # Scale gently to 90% HRR: VAM scales ~linearly with HRR above threshold
                scale = min(1.15, max(0.85, 0.90 / best_thresh_hrr))
                vma_mh = float(np.clip(best_thresh_vam * scale, vam_low, vam_high))
                confidence = "medium"
                method = "threshold_anchored_90hrr"

    # --- Method 3 (LOW): VCE-based fallback for low-HRR sports (skimo/hike) ---
    if not np.isfinite(vma_mh) and np.isfinite(top_q_vce) and top_q_vce > 0:
        # VCE is m+/h per %HRR point; at 88% HRR => VMA = VCE * 88
        vma_mh = float(np.clip(top_q_vce * 88.0, vam_low, vam_high))
        confidence = "low"
        method = "vce_median_88hrr"

    if not np.isfinite(vma_mh):
        return empty_result

    vma_kmh_eq = vma_mh * asc_factor

    return {
        "sport": sport,
        "vma_group": group_key,
        "vma_group_label": group_label,
        "vma_mh": round(vma_mh, 1),
        "vma_kmh_eq": round(vma_kmh_eq, 2),
        "best_vam_mh": round(best_vam_mh, 1),
        "best_speed_eq_kmh": round(best_speed_eq, 2) if np.isfinite(best_speed_eq) else np.nan,
        "median_vce": round(median_vce, 2) if np.isfinite(median_vce) else np.nan,
        "sample_count": sample_count,
        "high_hrr_count": high_hrr_count,
        "confidence": confidence,
        "method": method,
    }
