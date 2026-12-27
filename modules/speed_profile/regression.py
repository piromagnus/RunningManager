"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Pure numerical HR-vs-Speed regression helpers (weighted OLS & RANSAC outlier fit).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RANSACRegressor


def compute_weighted_regression(
    centers_df: pd.DataFrame,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Compute weighted linear regression on cluster centers (speed -> hr)."""
    x_values = centers_df["speed"].values
    y_values = centers_df["hr"].values
    epsilon = 1e-6
    speed_std_values = centers_df["speed_std"].values
    weights = 1.0 / (speed_std_values + epsilon)

    if len(x_values) < 2:
        return None, None, None, None

    design = np.vstack([x_values, np.ones(len(x_values))]).T
    w_sqrt = np.sqrt(np.diag(weights))
    params, _, _, _ = np.linalg.lstsq(w_sqrt @ design, w_sqrt @ y_values, rcond=None)
    slope, intercept = float(params[0]), float(params[1])

    y_pred = slope * x_values + intercept
    ss_res = float(np.sum(weights * (y_values - y_pred) ** 2))
    ss_tot = float(np.sum(weights * (y_values - np.average(y_values, weights=weights)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    std_err = float(np.sqrt(ss_res / (len(x_values) - 2))) if len(x_values) > 2 else 0.0
    return slope, intercept, r_squared, std_err


def _fit_regression_with_outliers(
    grouped: pd.DataFrame,
    x_domain: list[float],
) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Fit linear regression with RANSAC outlier detection on cluster summaries."""
    working = grouped.copy()
    if working.empty:
        return working, None

    x_values = pd.to_numeric(working["speed_mean"], errors="coerce").to_numpy(dtype=float)
    y_values = pd.to_numeric(working["hr_mean"], errors="coerce").to_numpy(dtype=float)
    valid_mask = np.isfinite(x_values) & np.isfinite(y_values)
    if valid_mask.sum() < 2:
        return working, None

    indices = np.where(valid_mask)[0]
    x = x_values[valid_mask].reshape(-1, 1)
    y = y_values[valid_mask]
    inlier_mask = np.ones(len(y), dtype=bool)

    if len(y) >= 4:
        y_median = float(np.median(y))
        mad = float(np.median(np.abs(y - y_median)))
        residual_threshold = mad if mad > 0 else 1.0
        min_samples = max(2, int(math.ceil(len(y) * 0.5)))
        try:
            ransac = RANSACRegressor(
                estimator=LinearRegression(),
                min_samples=min_samples,
                residual_threshold=residual_threshold,
                random_state=42,
            )
            ransac.fit(x, y)
            if ransac.inlier_mask_ is not None and ransac.inlier_mask_.sum() >= 2:
                inlier_mask = ransac.inlier_mask_
        except Exception:
            inlier_mask = np.ones(len(y), dtype=bool)

    working["is_outlier"] = False
    outlier_indices = indices[~inlier_mask]
    if outlier_indices.size > 0:
        outlier_col = int(working.columns.get_loc("is_outlier"))
        working.iloc[outlier_indices, outlier_col] = True

    x_fit = x[inlier_mask] if inlier_mask.sum() >= 2 else x
    y_fit = y[inlier_mask] if inlier_mask.sum() >= 2 else y
    if len(y_fit) < 2:
        return working, None

    model = LinearRegression()
    model.fit(x_fit, y_fit)
    slope = float(model.coef_[0])
    intercept = float(model.intercept_)
    r2 = float(model.score(x_fit, y_fit))

    x_start, x_end = float(x_domain[0]), float(x_domain[1])
    line_df = pd.DataFrame(
        {
            "speed_mean": [x_start, x_end],
            "hr_regression": [slope * x_start + intercept, slope * x_end + intercept],
            "equation": [f"HR = {slope:.3f} * v + {intercept:.3f}"] * 2,
            "r2": [r2, r2],
            "inliers": [int(inlier_mask.sum()), int(inlier_mask.sum())],
            "outliers": [int((~inlier_mask).sum()), int((~inlier_mask).sum())],
        }
    )
    return working, line_df
