"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts visualizations for HR Zones (GMM zones, border evolution, time in zones).
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from core.ui.echarts import PALETTE, bar_chart_option, base_option, line_chart_option

ZONE_COLORS = ["#38BDF8", "#10B981", "#FBBF24", "#F97316", "#FB7185"]


def build_activity_zones_option(zones_df: pd.DataFrame) -> Dict[str, Any]:
    """Bar chart of time spent per HR zone for a single activity."""
    if zones_df.empty:
        return base_option(title="Zones HR (GMM)")
    df = zones_df.copy()
    z_col = "zone" if "zone" in df.columns else df.columns[0]
    t_col = next(
        (c for c in ("minutes", "timeMin", "timeSec", "seconds", "pct") if c in df.columns),
        None,
    )
    if t_col is None:
        return base_option(title="Zones HR (GMM)")
    if t_col in {"timeSec", "seconds"}:
        df["_minutes"] = pd.to_numeric(df[t_col], errors="coerce").fillna(0.0) / 60.0
        t_col = "_minutes"
    return bar_chart_option(
        df,
        x_col=z_col,
        y_cols=[(t_col, "Minutes")],
        title="Temps par zone HR (GMM)",
        y_name="min",
        colors=[PALETTE[0]],
    )


def build_zone_borders_evolution_option(borders_df: pd.DataFrame) -> Dict[str, Any]:
    """Line chart of HR zone borders over time."""
    if borders_df.empty:
        return base_option(title="Évolution des frontières de zones HR")
    x_col = next((c for c in ("date", "weekStartDate", "activityDate") if c in borders_df.columns), None)
    if x_col is None:
        return base_option(title="Évolution des frontières de zones HR")
    y_cols = [
        (c, c)
        for c in borders_df.columns
        if c != x_col and any(tok in c.lower() for tok in ("z1", "z2", "z3", "z4", "z5", "border", "hr"))
    ][:5]
    return line_chart_option(
        borders_df.sort_values(x_col),
        x_col=x_col,
        y_cols=y_cols,
        title="Évolution des frontières de zones HR",
        y_name="bpm",
        colors=ZONE_COLORS,
        zoom=True,
    )


def build_weekly_zones_stacked_option(weekly_zones_df: pd.DataFrame) -> Dict[str, Any]:
    """Stacked bar chart of weekly time spent per HR zone."""
    if weekly_zones_df.empty:
        return base_option(title="Temps hebdomadaire par zone HR")
    x_col = next((c for c in ("weekStartDate", "week", "date") if c in weekly_zones_df.columns), None)
    if x_col is None:
        return base_option(title="Temps hebdomadaire par zone HR")
    zone_cols = [c for c in weekly_zones_df.columns if c.upper().startswith("Z") or "zone" in c.lower()]
    zone_cols = [c for c in zone_cols if c != x_col][:5]
    if not zone_cols:
        return base_option(title="Temps hebdomadaire par zone HR")
    return bar_chart_option(
        weekly_zones_df.sort_values(x_col),
        x_col=x_col,
        y_cols=[(c, c) for c in zone_cols],
        title="Temps passé dans chaque zone HR",
        y_name="min",
        stacked=True,
        colors=ZONE_COLORS,
        zoom=len(weekly_zones_df) > 16,
    )
