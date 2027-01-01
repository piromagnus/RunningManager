"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype


def filter_series_outliers(
    df: pd.DataFrame,
    value_col: str,
    reference_col: Optional[str] = None,
    *,
    window: float = 7.0,
    sigma: float = 3.0,
) -> pd.DataFrame:
    """Filter outliers using a Hampel-style median/MAD window and neighbor replacement.

    The window is defined on a reference axis:
    - If reference_col is datetime-like, window is interpreted in seconds.
    - If reference_col is numeric (e.g., cumulated_distance), window is in the same units.
    - If reference_col is None, the window is in sample counts (index order).

    Outliers are replaced by the mean of immediate neighbors (by reference order).
    Falls back to the window median when neighbors are missing.
    """
    if value_col not in df.columns:
        return df.copy()

    if reference_col is not None and reference_col not in df.columns:
        return df.copy()

    if window <= 0:
        return df.copy()

    result = df.copy()

    values = pd.to_numeric(result[value_col], errors="coerce").astype("float64")
    if reference_col is None:
        reference = pd.Series(np.arange(len(result)), index=result.index)
        window_span = float(window)
    else:
        reference = result[reference_col]
        if is_datetime64_any_dtype(reference) or reference.dtype == "object":
            ref_dt = pd.to_datetime(reference, errors="coerce", format="mixed", utc=True)
            if isinstance(window, (pd.Timedelta, str)):
                window_span = float(pd.to_timedelta(window).total_seconds())
            else:
                window_span = float(window)
            # Unit-agnostic float seconds (handles ns, us from Parquet, ms, s identically!)
            ref_min = ref_dt.min()
            if pd.isna(ref_min):
                reference = pd.Series(np.nan, index=result.index, dtype="float64")
            else:
                reference = (ref_dt - ref_min).dt.total_seconds().astype("float64")
        else:
            reference = pd.to_numeric(reference, errors="coerce")
            window_span = float(window)

    valid_mask = values.notna() & reference.notna()
    if valid_mask.sum() < 3:
        return result

    values_valid = values[valid_mask].to_numpy()
    refs_valid = reference[valid_mask].to_numpy()
    orig_positions = np.flatnonzero(valid_mask.to_numpy())

    order = np.argsort(refs_valid)
    values_sorted = values_valid[order]
    refs_sorted = refs_valid[order]
    positions_sorted = orig_positions[order]

    half_window = window_span / 2.0
    n = len(values_sorted)
    lefts = np.searchsorted(refs_sorted, refs_sorted - half_window, side="left")
    rights = np.searchsorted(refs_sorted, refs_sorted + half_window, side="right")
    widths = rights - lefts
    max_w = int(widths.max()) if n > 0 else 0

    replacements = values_sorted.copy()
    if n > 0 and 0 < max_w <= 64:
        # Vectorized 2D Hampel median/MAD in C (exact match to per-index window slicing)
        offsets = np.arange(max_w, dtype=np.int64)[None, :]
        idx_mat = lefts[:, None] + offsets
        valid_cell = idx_mat < rights[:, None]
        safe_idx = np.where(valid_cell, idx_mat, 0)
        win_mat = np.where(valid_cell, values_sorted[safe_idx], np.nan)

        medians = np.nanmedian(win_mat, axis=1)
        mads = np.nanmedian(np.abs(win_mat - medians[:, None]), axis=1)
        scales = 1.4826 * mads
        diffs = np.abs(values_sorted - medians)
        is_outlier = np.where(scales > 0, diffs > sigma * scales, diffs > 0)
        outlier_indices = np.flatnonzero(is_outlier)
        for idx in outlier_indices:
            prev_val = values_sorted[idx - 1] if idx - 1 >= 0 else np.nan
            next_val = values_sorted[idx + 1] if idx + 1 < n else np.nan
            if not np.isnan(prev_val) and not np.isnan(next_val):
                replacements[idx] = 0.5 * (prev_val + next_val)
            elif not np.isnan(prev_val):
                replacements[idx] = prev_val
            elif not np.isnan(next_val):
                replacements[idx] = next_val
            else:
                replacements[idx] = medians[idx]
    else:
        for idx in range(n):
            window_vals = values_sorted[lefts[idx] : rights[idx]]
            if len(window_vals) == 0:
                continue

            median_val = float(np.nanmedian(window_vals))
            mad = float(np.nanmedian(np.abs(window_vals - median_val)))
            scale = 1.4826 * mad

            current_val = values_sorted[idx]
            if scale > 0:
                is_out = abs(current_val - median_val) > sigma * scale
            else:
                is_out = abs(current_val - median_val) > 0

            if not is_out:
                continue

            prev_val = values_sorted[idx - 1] if idx - 1 >= 0 else np.nan
            next_val = values_sorted[idx + 1] if idx + 1 < n else np.nan
            neighbors = [val for val in (prev_val, next_val) if not np.isnan(val)]
            if neighbors:
                replacements[idx] = float(np.mean(neighbors))
            else:
                replacements[idx] = median_val

    filtered = values.copy()
    filtered.iloc[positions_sorted] = replacements
    result[value_col] = filtered
    return result
