"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts visualizations for the Activities detail view (timeseries & elevation).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from core.ui.downsampling import downsample_dataframe
from core.ui.echarts import PALETTE, base_option, line_chart_option


def build_timeseries_option(ts_df: pd.DataFrame) -> Dict[str, Any]:
    """Multi-series ECharts timeseries chart (HR, Speed, Elevation) with LTTB."""
    if ts_df.empty:
        return base_option(title="Timeseries")
    df = ts_df.copy()
    if "cumulated_distance" in df.columns:
        x_col, x_name = "cumulated_distance", "Distance (km)"
    else:
        df["_idx"] = np.arange(len(df))
        x_col, x_name = "_idx", "Échantillons"

    series_specs = []
    if "hr" in df.columns and df["hr"].notna().any():
        series_specs.append(("hr", "FC (bpm)"))
    if "paceKmh" in df.columns and df["paceKmh"].notna().any():
        series_specs.append(("paceKmh", "Vitesse (km/h)"))
    if "cadence" in df.columns and df["cadence"].notna().any():
        series_specs.append(("cadence", "Cadence"))

    return line_chart_option(
        df,
        x_col=x_col,
        y_cols=series_specs,
        title="Fréquence cardiaque, vitesse & cadence",
        x_name=x_name,
        zoom=True,
        max_points=800,
    )


def build_elevation_option(ts_df: pd.DataFrame) -> Dict[str, Any]:
    """Elevation profile ECharts area chart with LTTB downsampling."""
    if ts_df.empty or "elevationM" not in ts_df.columns:
        return base_option(title="Profil d'altitude")
    df = ts_df.copy()
    if "cumulated_distance" in df.columns:
        x_col, x_name = "cumulated_distance", "Distance (km)"
    else:
        df["_idx"] = np.arange(len(df))
        x_col, x_name = "_idx", "Points"
    plot_df = downsample_dataframe(df, x_col, "elevationM", max_points=800)
    return line_chart_option(
        plot_df,
        x_col=x_col,
        y_cols=[("elevationM", "Altitude (m)")],
        title="Profil d'altitude",
        x_name=x_name,
        y_name="m",
        area=True,
        zoom=True,
        max_points=800,
        colors=[PALETTE[2]],
    )
