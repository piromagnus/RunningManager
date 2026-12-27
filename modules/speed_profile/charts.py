"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts visualizations for Speed Profile (HR vs Speed, max speed curve, clusters).
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from core.ui.echarts import PALETTE, base_option, line_chart_option, scatter_chart_option


def build_speed_profile_curve_option(profile_df: pd.DataFrame) -> Dict[str, Any]:
    """Maximal sustainable speed vs duration curve in ECharts."""
    if profile_df.empty:
        return base_option(title="Profil de vitesse maximale")
    x_col = next((c for c in ("durationSec", "duration", "window_sec", "distanceKm") if c in profile_df.columns), None)
    y_col = next(
        (c for c in ("speedEqKmh", "speedKmh", "speed_eq_km_h", "speed_km_h") if c in profile_df.columns), None
    )
    if x_col is None or y_col is None:
        return base_option(title="Profil de vitesse maximale")
    return line_chart_option(
        profile_df.sort_values(x_col),
        x_col=x_col,
        y_cols=[(y_col, "Vitesse (km/h)")],
        title="Profil de vitesse maximale",
        x_name=x_col,
        y_name="km/h",
        area=True,
        smooth=True,
        colors=[PALETTE[0]],
    )


def build_hr_vs_speed_option(df: pd.DataFrame) -> Dict[str, Any]:
    """Scatter chart of HR vs equivalent/actual speed."""
    if df.empty:
        return base_option(title="Relation FC vs Vitesse")
    x_col = next((c for c in ("speed_eq_km_h", "paceKmh", "speedEqKmh", "speedKmh") if c in df.columns), None)
    y_col = next((c for c in ("hr", "avgHr") if c in df.columns), None)
    if x_col is None or y_col is None:
        return base_option(title="Relation FC vs Vitesse")
    grp_col = "cluster" if "cluster" in df.columns else ("sportType" if "sportType" in df.columns else None)
    return scatter_chart_option(
        df,
        x_col=x_col,
        y_col=y_col,
        group_col=grp_col,
        title="Relation FC vs Vitesse",
        x_name="Vitesse (km/h)",
        y_name="FC (bpm)",
    )
