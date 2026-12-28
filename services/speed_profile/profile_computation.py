"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from services.speed_profile import hr_speed_analysis, preprocessing


def _rolling_centered_mean_max(values: np.ndarray, window_size: int) -> float:
    """Exact O(N) prefix-sum max of centered rolling mean (min_periods=1)."""
    n = values.size
    if n == 0:
        return float("nan")
    valid = ~np.isnan(values)
    if not valid.any():
        return float("nan")
    filled = np.where(valid, values, 0.0)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(filled, out=csum[1:])
    ccnt = np.empty(n + 1, dtype=np.int64)
    ccnt[0] = 0
    np.cumsum(valid, out=ccnt[1:])

    idx = np.arange(n, dtype=np.int64)
    half_left = window_size // 2
    half_right = window_size - half_left
    left = np.clip(idx - half_left, 0, n)
    right = np.clip(idx + half_right, 0, n)
    counts = ccnt[right] - ccnt[left]
    sums = csum[right] - csum[left]
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(counts > 0, sums / counts, np.nan)
    return float(np.nanmax(means))


def compute_speed_eq_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add speed_eq_km_h column using vectorized Minetti (2002) energy cost model."""
    df = df.copy()

    energy_cost_walking_flat = 2.5
    energy_cost_running_flat = 3.6
    walking_threshold = 6.0

    if "grade_ma_10" not in df.columns:
        if "grade" in df.columns:
            df = preprocessing.moving_average(df, window_size=10, col="grade")
        else:
            df["grade_ma_10"] = 0.0

    if "speed_km_h" not in df.columns:
        df["speed_eq_km_h"] = np.nan
        return df

    speed = pd.to_numeric(df["speed_km_h"], errors="coerce").to_numpy(dtype=np.float64)
    grade = pd.to_numeric(df["grade_ma_10"], errors="coerce").to_numpy(dtype=np.float64)
    grade = np.where(np.isnan(grade), 0.0, grade)
    g = np.clip(grade, -0.5, 0.5)

    # Exact Horner polynomials matching minetti.minetti_energy_cost_{walking,running}
    cost_walk = ((((280.5 * g - 58.7) * g - 76.8) * g + 51.9) * g + 19.6) * g + 2.5
    cost_run = ((((155.4 * g - 30.4) * g - 43.3) * g + 46.3) * g + 19.5) * g + 3.6

    valid = (~np.isnan(speed)) & (speed > 0.0)
    ratio = np.where(
        speed <= walking_threshold,
        cost_walk / energy_cost_walking_flat,
        cost_run / energy_cost_running_flat,
    )
    df["speed_eq_km_h"] = np.where(valid, np.maximum(0.0, speed * ratio), np.nan)
    return df


def compute_max_speed_profiles(df: pd.DataFrame, window_sizes: List[int]) -> pd.DataFrame:
    """Compute maximum rolling average speed profiles for raw and equivalent speed."""
    df = df.copy()

    if "speed_km_h_ma_10" not in df.columns:
        df = preprocessing.moving_average(df, window_size=10, col="speed_km_h")
        df = df.rename(columns={"speed_km_h_ma_10": "speed_km_h_smooth"})
    else:
        df = df.rename(columns={"speed_km_h_ma_10": "speed_km_h_smooth"})

    if "grade_ma_10" not in df.columns:
        if "grade" in df.columns:
            df = preprocessing.moving_average(df, window_size=10, col="grade")
        else:
            df["grade_ma_10"] = 0.0

    if "speed_eq_km_h" not in df.columns:
        df = compute_speed_eq_column(df)

    speed_arr = pd.to_numeric(df["speed_km_h_smooth"], errors="coerce").to_numpy(dtype=np.float64)
    speed_eq_arr = pd.to_numeric(df["speed_eq_km_h"], errors="coerce").to_numpy(dtype=np.float64)

    # Precompute prefix sums ONCE for O(N) evaluation across all 35+ window sizes
    n = speed_arr.size
    idx = np.arange(n, dtype=np.int64)

    def _prefix(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid = ~np.isnan(arr)
        cs = np.empty(n + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(np.where(valid, arr, 0.0), out=cs[1:])
        cc = np.empty(n + 1, dtype=np.int64)
        cc[0] = 0
        np.cumsum(valid, out=cc[1:])
        return cs, cc

    cs_s, cc_s = _prefix(speed_arr)
    cs_eq, cc_eq = _prefix(speed_eq_arr)
    has_s = cc_s[-1] > 0
    has_eq = cc_eq[-1] > 0

    results = []
    activity_duration_sec = preprocessing.activity_duration_seconds(df)
    for window_sec in window_sizes:
        if window_sec > activity_duration_sec or n == 0:
            max_speed = np.nan
            max_speed_eq = np.nan
        else:
            half_left = window_sec // 2
            half_right = window_sec - half_left
            left = np.clip(idx - half_left, 0, n)
            right = np.clip(idx + half_right, 0, n)
            if has_s:
                cnt_s = cc_s[right] - cc_s[left]
                with np.errstate(divide="ignore", invalid="ignore"):
                    max_speed = float(np.nanmax(np.where(cnt_s > 0, (cs_s[right] - cs_s[left]) / cnt_s, np.nan)))
            else:
                max_speed = np.nan
            if has_eq:
                cnt_eq = cc_eq[right] - cc_eq[left]
                with np.errstate(divide="ignore", invalid="ignore"):
                    max_speed_eq = float(
                        np.nanmax(np.where(cnt_eq > 0, (cs_eq[right] - cs_eq[left]) / cnt_eq, np.nan))
                    )
            else:
                max_speed_eq = np.nan

        results.append(
            {
                "windowSec": window_sec,
                "maxSpeedKmh": None if pd.isna(max_speed) else float(max_speed),
                "maxSpeedEqKmh": None if pd.isna(max_speed_eq) else float(max_speed_eq),
            }
        )

    return pd.DataFrame(results)


def compute_speed_profile_cloud(df: pd.DataFrame, window_sizes: List[int]) -> pd.DataFrame:
    """Compute per-window max speeds with associated HR values."""
    if df.empty or "speed_km_h" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    if "hr" not in df.columns:
        df["hr"] = np.nan

    df["speed_km_h"] = pd.to_numeric(df["speed_km_h"], errors="coerce")
    df["hr"] = pd.to_numeric(df["hr"], errors="coerce")
    if df["speed_km_h"].isna().all():
        return pd.DataFrame()

    if "speed_km_h_ma_10" not in df.columns:
        df = preprocessing.moving_average(df, window_size=10, col="speed_km_h")
        df = df.rename(columns={"speed_km_h_ma_10": "speed_km_h_smooth"})
    else:
        df = df.rename(columns={"speed_km_h_ma_10": "speed_km_h_smooth"})

    if "hr_ma_10" not in df.columns:
        df = preprocessing.moving_average(df, window_size=10, col="hr")
        df = df.rename(columns={"hr_ma_10": "hr_smooth"})
    else:
        df = df.rename(columns={"hr_ma_10": "hr_smooth"})

    if "grade_ma_10" not in df.columns:
        if "grade" in df.columns:
            df = preprocessing.moving_average(df, window_size=10, col="grade")
        else:
            df["grade_ma_10"] = 0.0

    df = compute_speed_eq_column(df)

    max_speeds, hr_at_max_speeds = hr_speed_analysis.compute_profile(
        df, "speed_km_h_smooth", "hr_smooth", window_sizes, 0
    )
    max_speed_eqs, hr_at_max_speed_eqs = hr_speed_analysis.compute_profile(
        df, "speed_eq_km_h", "hr_smooth", window_sizes, 0
    )

    rows = []
    for window_sec in window_sizes:
        max_speed = max_speeds.get(window_sec)
        max_speed_eq = max_speed_eqs.get(window_sec)
        hr_at_max_speed = hr_at_max_speeds.get(window_sec)
        hr_at_max_speed_eq = hr_at_max_speed_eqs.get(window_sec)

        rows.append(
            {
                "windowSec": window_sec,
                "maxSpeedKmh": float(max_speed) if pd.notna(max_speed) else None,
                "maxSpeedEqKmh": float(max_speed_eq) if pd.notna(max_speed_eq) else None,
                "hrAtMaxSpeed": float(hr_at_max_speed) if pd.notna(hr_at_max_speed) else None,
                "hrAtMaxSpeedEq": float(hr_at_max_speed_eq)
                if pd.notna(hr_at_max_speed_eq)
                else None,
            }
        )

    return pd.DataFrame(rows)
