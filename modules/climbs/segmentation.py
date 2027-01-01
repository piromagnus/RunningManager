"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Climb/descent segmentation and vertical performance metrics for
BACKCOUNTRY_SKI, TRAIL_RUN, HIKE, and RIDE activities.

Pipeline: GPS/Haversine distance -> barometric spike filter -> centered
rolling-median smoothing -> uniform 10 m distance grid -> scipy find_peaks
(prominence) for summits/valleys -> per-segment vertical metrics
(moving & elapsed VAM, grade, %HRR, cardiac efficiency, Minetti speed-eq,
cycling W/kg, anomaly flags) -> uphill VMA estimation (3 confidence methods).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from core.metrics.physiological import minetti_running_cost

CLIMB_SPORTS: Tuple[str, ...] = ("BACKCOUNTRY_SKI", "TRAIL_RUN", "HIKE", "RIDE")

SPORT_CLIMB_PARAMS: Dict[str, Dict[str, float]] = {
    "BACKCOUNTRY_SKI": {
        "smooth_s": 30.0,
        "prominence_m": 50.0,
        "min_gain_m": 30.0,
        "min_dist_m": 100.0,
        "pause_kmh": 1.5,
        "max_grade": 0.60,
        "vam_low": 150.0,
        "vam_high": 1000.0,
    },
    "TRAIL_RUN": {
        "smooth_s": 20.0,
        "prominence_m": 30.0,
        "min_gain_m": 20.0,
        "min_dist_m": 80.0,
        "pause_kmh": 1.5,
        "max_grade": 0.50,
        "vam_low": 200.0,
        "vam_high": 1800.0,
    },
    "HIKE": {
        "smooth_s": 30.0,
        "prominence_m": 40.0,
        "min_gain_m": 25.0,
        "min_dist_m": 100.0,
        "pause_kmh": 1.0,
        "max_grade": 0.60,
        "vam_low": 100.0,
        "vam_high": 1000.0,
    },
    "RIDE": {
        "smooth_s": 15.0,
        "prominence_m": 50.0,
        "min_gain_m": 30.0,
        "min_dist_m": 300.0,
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
    "RIDE": 0.02,
}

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
    elev_smooth = (
        pd.Series(elev_clean).rolling(window=smooth_window, min_periods=1, center=True).median().to_numpy(dtype=float)
    )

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

    # --- Peak detection on +elev (summits) and -elev (valleys) ---
    prominence = float(params["prominence_m"])
    summits, _ = find_peaks(grid_elev, prominence=prominence)
    valleys, _ = find_peaks(-grid_elev, prominence=prominence)

    critical_idx = sorted(set([0, len(grid_m) - 1, *summits.tolist(), *valleys.tolist()]))
    if len(critical_idx) < 2:
        return _empty_segments(activity_id, sport)

    # Map each critical grid index to original data entry/exit indices.
    # During a pause at constant distance, multiple original points share the
    # same cum_dist. entry_idx = first point at that distance, exit_idx = last.
    critical_distances = [float(grid_m[i]) for i in critical_idx]
    entry_indices: list[int] = []
    exit_indices: list[int] = []
    for cd in critical_distances:
        tol = _GRID_STEP_M * 0.6
        mask = np.abs(cum_dist_m - cd) <= tol
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            # Fallback: nearest point
            nearest = int(np.argmin(np.abs(cum_dist_m - cd)))
            entry_indices.append(nearest)
            exit_indices.append(nearest)
        else:
            entry_indices.append(int(idxs[0]))
            exit_indices.append(int(idxs[-1]))

    # --- Build segments between consecutive critical points ---
    pause_kmh = float(params["pause_kmh"])
    min_gain_m = float(params["min_gain_m"])
    min_dist_m = float(params["min_dist_m"])
    max_grade = float(params["max_grade"])
    vam_low = float(params["vam_low"])
    vam_high = float(params["vam_high"])
    hr_range = max(hr_max - hr_rest, 1.0)

    rows: list[Dict[str, Any]] = []
    segment_id = 0
    for ci in range(len(critical_idx) - 1):
        i0 = critical_idx[ci]
        i1 = critical_idx[ci + 1]
        if i1 <= i0:
            continue

        seg_dist_m = float(grid_m[i1] - grid_m[i0])
        seg_elev_delta = float(grid_elev[i1] - grid_elev[i0])

        is_climb = seg_elev_delta > 0
        elev_gain = max(0.0, seg_elev_delta) if is_climb else 0.0
        elev_loss = max(0.0, -seg_elev_delta) if not is_climb else 0.0
        abs_elev_change = abs(seg_elev_delta)

        # Filter: minimum gain and distance
        if abs_elev_change < min_gain_m or seg_dist_m < min_dist_m:
            continue

        # Original data slice for this segment.
        # START: use exit_idx of start critical (skip any pause AT the start point,
        #        e.g. transition pause at a summit before descending).
        # END: use exit_idx of end critical (include any pause AT the end point
        #      in elapsed time, e.g. summit transition after a climb).
        orig_start = exit_indices[ci]
        orig_end = exit_indices[ci + 1]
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
    params = SPORT_CLIMB_PARAMS.get(sport, SPORT_CLIMB_PARAMS["TRAIL_RUN"])
    return float(params["vam_low"]), float(params["vam_high"])


def estimate_uphill_vma(
    climbs_df: pd.DataFrame,
    *,
    sport: str,
    distance_eq_factor: float = 0.01,
) -> Dict[str, Any]:
    """Estimate sport-specific uphill VMA (m+/h AND km/h-eq) from segmented climbs.

    Three confidence methods:
    1. HIGH: duration-binned max VAM at %HRR >= 0.80 + power-law VAM(T)=a*T^b at T=6min
       (requires >= 3 high-HRR climbs spanning >= 2 duration bins).
    2. MEDIUM: threshold-anchored climbs (%HRR >= 0.78, 3-25 min) max VAM scaled to 90% HRR.
    3. LOW: median top-quartile vceMhPerPctHrr x 88% HRR (fallback for skimo/hike
       where athlete rarely exceeds 0.78 HRR).

    Returns dict with sport, vma_mh, vma_kmh_eq, best_vam_mh, best_speed_eq_kmh,
    median_vce, sample_count, high_hrr_count, confidence, method.
    """
    vam_low, vam_high = _plausible_vam_range(sport)
    asc_factor = ASC_FACTOR_BY_SPORT.get(sport, distance_eq_factor)

    empty_result: Dict[str, Any] = {
        "sport": sport,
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
    # Filter valid climb segments
    if "segmentType" in df.columns:
        df = df[df["segmentType"] == "climb"]
    if "isAnomaly" in df.columns:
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
