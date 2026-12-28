"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts visualizations for HR Zones (GMM zones, border evolution, time in zones).
Each zone Z1..Z5 receives a distinct semantic color (blue -> emerald -> amber -> orange -> rose).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd

from core.ui.echarts import bar_chart_option, base_option, line_chart_option

# Distinct semantic progression from easy (Z1) to maximal (Z5)
ZONE_COLORS: List[str] = ["#38BDF8", "#10B981", "#FBBF24", "#F97316", "#FB7185", "#A78BFA"]


def _zone_color(label: Any, fallback_idx: int) -> str:
    """Resolve a deterministic color for zone label/index (Z1 -> blue .. Z5 -> rose)."""
    m = re.search(r"(\d+)", str(label or ""))
    if m:
        z_num = max(1, int(m.group(1)))
        return ZONE_COLORS[(z_num - 1) % len(ZONE_COLORS)]
    return ZONE_COLORS[fallback_idx % len(ZONE_COLORS)]


def build_activity_zones_option(zones_df: pd.DataFrame) -> Dict[str, Any]:
    """Bar chart of time spent per HR zone for a single activity (distinct color per zone)."""
    if zones_df.empty:
        return base_option(title="Zones HR (GMM)")
    df = zones_df.copy()
    if "zone" in df.columns:
        df["_sort_z"] = pd.to_numeric(df["zone"], errors="coerce")
        df = df.sort_values("_sort_z", na_position="last").reset_index(drop=True)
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

    labels = [str(v) for v in df[z_col].tolist()]
    values = pd.to_numeric(df[t_col], errors="coerce").fillna(0.0).tolist()
    opt = base_option(title="Temps par zone HR (GMM)", y_name="min", zoom=False, legend=False)
    opt["xAxis"]["data"] = labels
    opt["series"] = [
        {
            "name": "Minutes",
            "type": "bar",
            "barMaxWidth": 44,
            "data": [
                {
                    "value": round(float(val), 2),
                    "itemStyle": {
                        "color": _zone_color(lbl, idx),
                        "borderRadius": [4, 4, 0, 0],
                    },
                }
                for idx, (lbl, val) in enumerate(zip(labels, values))
            ],
        }
    ]
    return opt


def build_zone_borders_evolution_option(borders_df: pd.DataFrame) -> Dict[str, Any]:
    """Line chart of HR zone borders over time (distinct color per threshold)."""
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
    colors = [_zone_color(lbl, idx) for idx, (_, lbl) in enumerate(y_cols)]
    return line_chart_option(
        df.sort_values(x_col),
        x_col=x_col,
        y_cols=y_cols,
        title="Évolution des frontières de zones HR",
        y_name="bpm",
        colors=colors,
        zoom=True,
    )


def build_weekly_zones_stacked_option(weekly_zones_df: pd.DataFrame) -> Dict[str, Any]:
    """Stacked bar chart of weekly time spent per HR zone (distinct color per zone)."""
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
        colors = [_zone_color(c, idx) for idx, c in enumerate(zone_cols)]
        return bar_chart_option(
            piv,
            x_col=x_col,
            y_cols=[(c, str(c)) for c in zone_cols],
            title="Temps hebdomadaire par zone HR",
            y_name="min",
            stacked=True,
            colors=colors,
            zoom=len(piv) > 16,
        )

    zone_cols = [c for c in df.columns if c.upper().startswith("Z") or "zone" in c.lower()]
    zone_cols = [c for c in zone_cols if c != x_col][:5]
    if not zone_cols:
        return base_option(title="Temps hebdomadaire par zone HR")
    colors = [_zone_color(c, idx) for idx, c in enumerate(zone_cols)]
    return bar_chart_option(
        df.sort_values(x_col),
        x_col=x_col,
        y_cols=[(c, c) for c in zone_cols],
        title="Temps passé dans chaque zone HR",
        y_name="min",
        stacked=True,
        colors=colors,
        zoom=len(df) > 16,
    )
