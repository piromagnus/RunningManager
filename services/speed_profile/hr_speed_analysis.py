"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.cluster import KMeans

from services.speed_profile import preprocessing


def compute_hr_speed_shift(
    df: pd.DataFrame,
    hr_col: str = "hr",
    speed_col: str = "speed_km_h",
    min_hr: int = 120,
) -> Tuple[int, float]:
    """Compute optimal HR shift for maximum correlation with speed (vectorized NumPy)."""
    sub = df[df[hr_col] > min_hr]
    if sub.empty:
        return 0, 0.0

    hr_smooth = sub[hr_col].rolling(window=10, min_periods=1, center=True).mean().to_numpy(dtype=np.float64)
    speed_smooth = sub[speed_col].rolling(window=10, min_periods=1, center=True).mean().to_numpy(dtype=np.float64)
    n = hr_smooth.size
    if n < 2:
        return 0, 0.0

    # Fast exact path when neither series has NaNs (true for >99% of activities):
    # FFT/correlate computes all 121 lagged dot products in O(N log N) instead of 121 scans.
    has_nan = bool(np.isnan(hr_smooth).any() or np.isnan(speed_smooth).any())
    best_correlation = 0.0
    best_offset = 0

    if not has_nan:
        cs_s = np.concatenate([[0.0], np.cumsum(speed_smooth)])
        cs_s2 = np.concatenate([[0.0], np.cumsum(speed_smooth * speed_smooth)])
        cs_h = np.concatenate([[0.0], np.cumsum(hr_smooth)])
        cs_h2 = np.concatenate([[0.0], np.cumsum(hr_smooth * hr_smooth)])
        for offset in range(-60, 61):
            m = n - abs(offset)
            if m <= 1:
                continue
            if offset == 0:
                dot = float(np.dot(speed_smooth, hr_smooth))
                sum_s, sum_s2 = cs_s[n], cs_s2[n]
                sum_h, sum_h2 = cs_h[n], cs_h2[n]
            elif offset > 0:
                dot = float(np.dot(speed_smooth[offset:], hr_smooth[:-offset]))
                sum_s = cs_s[n] - cs_s[offset]
                sum_s2 = cs_s2[n] - cs_s2[offset]
                sum_h = cs_h[n - offset]
                sum_h2 = cs_h2[n - offset]
            else:
                k = -offset
                dot = float(np.dot(speed_smooth[:-k], hr_smooth[k:]))
                sum_s = cs_s[n - k]
                sum_s2 = cs_s2[n - k]
                sum_h = cs_h[n] - cs_h[k]
                sum_h2 = cs_h2[n] - cs_h2[k]
            var_s = sum_s2 - (sum_s * sum_s) / m
            var_h = sum_h2 - (sum_h * sum_h) / m
            denom_sq = var_s * var_h
            if denom_sq > 0.0:
                corr = (dot - (sum_s * sum_h) / m) / np.sqrt(denom_sq)
                if abs(corr) > abs(best_correlation):
                    best_correlation = float(corr)
                    best_offset = offset
        return best_offset, best_correlation

    for offset in range(-60, 61):
        if offset == 0:
            a, b = speed_smooth, hr_smooth
        elif offset > 0:
            if offset >= n:
                continue
            a, b = speed_smooth[offset:], hr_smooth[:-offset]
        else:
            k = -offset
            if k >= n:
                continue
            a, b = speed_smooth[:-k], hr_smooth[k:]
        mask = (~np.isnan(a)) & (~np.isnan(b))
        if int(mask.sum()) > 1:
            am, bm = a[mask], b[mask]
            da = am - am.mean()
            db = bm - bm.mean()
            denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
            if denom > 0.0:
                corr = float(np.dot(da, db) / denom)
                if abs(corr) > abs(best_correlation):
                    best_correlation = corr
                    best_offset = offset

    return best_offset, best_correlation


def cluster_based_analysis(
    df: pd.DataFrame,
    best_offset: int,
    n_clusters: int = 7,
    r_threshold: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """Perform cluster-based HR vs Speed analysis."""
    df = df.copy()

    if df.empty or "hr_shifted" not in df.columns or "speed_smooth" not in df.columns:
        return np.array([]), np.array([]), np.array([]), 0.0, 0.0, 0.0, 0.0

    df = df.reset_index(drop=True)

    X = df[["hr_shifted", "speed_smooth"]].dropna()
    if len(X) < n_clusters:
        return np.array([]), np.array([]), np.array([]), 0.0, 0.0, 0.0, 0.0

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=3)
    clusters = kmeans.fit_predict(X.values)

    clusters_full = np.full(len(df), -1, dtype=int)
    valid_indices = X.index.values
    valid_indices = valid_indices[(valid_indices >= 0) & (valid_indices < len(df))]
    if len(valid_indices) == len(clusters):
        clusters_full[valid_indices] = clusters
    else:
        clusters_full[: len(clusters)] = clusters[: len(clusters_full)]

    cluster_centers = kmeans.cluster_centers_

    if len(cluster_centers) < 2:
        return (
            clusters_full,
            cluster_centers,
            np.arange(len(cluster_centers)),
            0.0,
            0.0,
            0.0,
            0.0,
        )

    slope, intercept, r_value, p_value, std_err = stats.linregress(
        cluster_centers[:, 0], cluster_centers[:, 1]
    )

    if abs(r_value) < r_threshold and len(cluster_centers) > 1:
        n_centers = len(cluster_centers)
        remove_count = max(1, int(n_centers * 0.2))

        best_r_squared = -1
        best_filtered_centers = None
        best_keep_mask = None

        for clusters_to_remove in itertools.combinations(range(n_centers), remove_count):
            keep_mask = np.ones(n_centers, dtype=bool)
            keep_mask[list(clusters_to_remove)] = False

            current_centers = cluster_centers[keep_mask]

            if len(current_centers) > 1:
                s, i, r, _, se = stats.linregress(current_centers[:, 0], current_centers[:, 1])
                current_r_squared = r**2

                if current_r_squared > best_r_squared:
                    best_r_squared = current_r_squared
                    best_filtered_centers = current_centers
                    best_keep_mask = keep_mask

        if best_filtered_centers is not None:
            filtered_cluster_centers = best_filtered_centers
            filtered_cluster_ids = np.arange(n_clusters)[best_keep_mask]
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                filtered_cluster_centers[:, 0], filtered_cluster_centers[:, 1]
            )
        else:
            filtered_cluster_centers = cluster_centers
            filtered_cluster_ids = np.arange(n_clusters)
    else:
        filtered_cluster_centers = cluster_centers
        filtered_cluster_ids = np.arange(n_clusters)

    r_squared = r_value**2

    return (
        clusters_full,
        filtered_cluster_centers,
        filtered_cluster_ids,
        slope,
        intercept,
        r_squared,
        std_err,
    )


def compute_profile(
    df: pd.DataFrame,
    col: str,
    additional_col: Optional[str],
    window_sizes: List[int],
    best_offset: int,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Compute max average speeds/HRs for different window sizes."""
    max_avg_values: Dict[int, float] = {}
    max_avg_additional_values: Dict[int, float] = {}
    activity_duration_sec = preprocessing.activity_duration_seconds(df)

    for window_size in window_sizes:
        if window_size > activity_duration_sec:
            max_avg_values[window_size] = np.nan
            if additional_col is not None:
                max_avg_additional_values[window_size] = np.nan
            continue

        rolling_avg = df[col].rolling(window=window_size, min_periods=1, center=True).mean()
        max_avg = rolling_avg.max()
        max_avg_idx = rolling_avg.idxmax()

        max_avg_values[window_size] = max_avg

        if additional_col is not None:
            if pd.notna(max_avg_idx):
                half_window = window_size // 2
                start_idx = max(0, int(max_avg_idx) - half_window)
                end_idx = min(len(df), int(max_avg_idx) + half_window + 1)
                additional_avg = df.loc[start_idx:end_idx, additional_col].mean()
            else:
                additional_avg = None
            max_avg_additional_values[window_size] = additional_avg

    return max_avg_values, max_avg_additional_values


def profile_based_analysis(
    df: pd.DataFrame, best_offset: int, window_sizes: Optional[List[int]] = None
) -> Tuple[float, float, float, float]:
    """Perform profile-based HR vs Speed analysis."""
    if window_sizes is None:
        window_sizes = [
            15,
            20,
            30,
            60,
            120,
            180,
            240,
            300,
            360,
            420,
            480,
            540,
            600,
            660,
            720,
            780,
            840,
            900,
            960,
            1020,
            1080,
            1140,
            1200,
            1320,
            1440,
            1560,
            1680,
            1920,
            2160,
            2400,
            2640,
            2880,
            3120,
            3360,
            3600,
        ]

    df = df.copy()
    df = df[df["hr"] > 120].copy()
    if df.empty:
        return 0.0, 0.0, 0.0, 0.0

    df = preprocessing.moving_average(df, window_size=10, col="hr")
    df = preprocessing.moving_average(df, window_size=10, col="speed_km_h")
    df.rename(columns={"hr_ma_10": "hr_smooth", "speed_km_h_ma_10": "speed_smooth"}, inplace=True)

    df["hr_shifted"] = df["hr_smooth"].shift(best_offset)

    max_avg_speeds, max_avg_additional_values = compute_profile(
        df, "speed_smooth", "hr_shifted", window_sizes, best_offset
    )
    max_avg_hrs, _ = compute_profile(df, "hr_shifted", None, window_sizes, best_offset)

    x_values = list(max_avg_hrs.values())
    y_values = list(max_avg_speeds.values())
    valid_pairs = [(x, y) for x, y in zip(x_values, y_values) if pd.notna(x) and pd.notna(y)]

    if len(valid_pairs) < 2:
        return 0.0, 0.0, 0.0, 0.0

    x_values, y_values = zip(*valid_pairs)
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_values, y_values)
    r_squared = r_value**2

    return slope, intercept, r_squared, std_err
