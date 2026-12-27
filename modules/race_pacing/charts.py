"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts visualizations for Race Pacing (segmented elevation & segment deltas).
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from core.ui.echarts import PALETTE, bar_chart_option, base_option, line_chart_option


def build_pacer_elevation_option(metrics_df: pd.DataFrame) -> Dict[str, Any]:
    """Course elevation profile in ECharts with LTTB."""
    if metrics_df.empty or "elevationM" not in metrics_df.columns:
        return base_option(title="Profil de la course")
    x_col = "cumulated_distance" if "cumulated_distance" in metrics_df.columns else metrics_df.columns[0]
    return line_chart_option(
        metrics_df,
        x_col=x_col,
        y_cols=[("elevationM", "Altitude (m)")],
        title="Profil altimétrique du parcours",
        x_name="Distance (km)",
        y_name="m",
        area=True,
        zoom=True,
        max_points=800,
        colors=[PALETTE[0]],
    )


def build_pacer_deltas_option(comparison_df: pd.DataFrame) -> Dict[str, Any]:
    """Bar chart of planned vs actual time deltas per race segment."""
    if comparison_df.empty:
        return base_option(title="Deltas par segment")
    x_col = next(
        (c for c in ("segmentLabel", "segmentId", "segment", "startKm") if c in comparison_df.columns),
        comparison_df.columns[0],
    )
    y_col = next((c for c in ("deltaSec", "timeDeltaSec", "deltaMin") if c in comparison_df.columns), None)
    if y_col is None:
        return base_option(title="Deltas par segment")
    return bar_chart_option(
        comparison_df,
        x_col=x_col,
        y_cols=[(y_col, "Delta (s)")],
        title="Deltas par segment (Réalisé - Prévu)",
        y_name="s",
        colors=[PALETTE[1]],
    )
