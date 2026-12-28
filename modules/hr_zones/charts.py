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
    if "zone_label" in df.columns:
        z_col = "zone_label"
    elif "zone" in df.columns:
        df["_zone_label"] = df["zone"].map(lambda z: f"Z{int(z)}" if pd.notna(z) else "?")
        z_col = "_zone_label"
    else:
        z_col = df.columns[0]
    t_col = next(
        (c for c in ("minutes", "timeMin", "time_seconds", "timeSec", "seconds", "pct_time", "pct") if c in df.columns),
        None,
    )
    if t_col is None:
        return base_option(title="Zones HR (GMM)")
    if t_col in {"time_seconds", "timeSec", "seconds"}:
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
    df = borders_df.copy()
    x_col = next((c for c in ("startDate", "date", "weekStartDate", "activityDate") if c in df.columns), None)
    if x_col is None:
        return base_option(title="Évolution des frontières de zones HR")
    df[x_col] = df[x_col].astype(str).str.slice(0, 10)
    named_borders = [
        ("hrZone_z1_upper", "Z1/Z2"),
        ("hrZone_z2_upper", "Z2/Z3"),
        ("hrZone_z3_upper", "Z3/Z4"),
        ("hrZone_z4_upper", "Z4/Z5"),
    ]
    y_cols = [(c, lbl) for c, lbl in named_borders if c in df.columns]
    if not y_cols:
        y_cols = [
            (c, c)
            for c in df.columns
            if c != x_col and any(tok in c.lower() for tok in ("z1", "z2", "z3", "z4", "z5", "border"))
        ][:5]
    return line_chart_option(
        df.sort_values(x_col),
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
    df = weekly_zones_df.copy()
    x_col = next((c for c in ("weekLabel", "weekStartDate", "week", "date") if c in df.columns), None)
    if x_col is None:
        return base_option(title="Temps hebdomadaire par zone HR")

    # Handle long-format output from HrZonesService.build_weekly_zone_data
    if "zone_label" in df.columns and "time_seconds" in df.columns:
        df["_min"] = pd.to_numeric(df["time_seconds"], errors="coerce").fillna(0.0) / 60.0
        df[x_col] = df[x_col].astype(str).str.slice(0, 10)
        piv = (
            df.pivot_table(index=x_col, columns="zone_label", values="_min", aggfunc="sum", fill_value=0.0)
            .reset_index()
            .sort_values(x_col)
        )
        zone_cols = sorted([c for c in piv.columns if c != x_col])
        return bar_chart_option(
            piv,
            x_col=x_col,
            y_cols=[(c, str(c)) for c in zone_cols],
            title="Temps hebdomadaire par zone HR",
            y_name="min",
            stacked=True,
            colors=ZONE_COLORS,
            zoom=len(piv) > 16,
        )

    zone_cols = [c for c in df.columns if c.upper().startswith("Z") or "zone" in c.lower()]
    zone_cols = [c for c in zone_cols if c != x_col][:5]
    if not zone_cols:
        return base_option(title="Temps hebdomadaire par zone HR")
    return bar_chart_option(
        df.sort_values(x_col),
        x_col=x_col,
        y_cols=[(c, c) for c in zone_cols],
        title="Temps passé dans chaque zone HR",
        y_name="min",
        stacked=True,
        colors=ZONE_COLORS,
        zoom=len(df) > 16,
    )
