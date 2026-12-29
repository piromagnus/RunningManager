"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts builders for Analytics (planned vs actual & category breakdown).
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from core.sports import sport_label
from core.ui.echarts import PALETTE, SPORT_COLORS, bar_chart_option, base_option


def build_planned_vs_actual_option(
    df: pd.DataFrame,
    *,
    x_col: str,
    planned_col: str,
    actual_col: str,
    title: str,
    y_name: str,
    include_planned: bool = True,
) -> Dict[str, Any]:
    """Grouped ECharts bar chart comparing planned vs actual metric totals."""
    if df.empty:
        return base_option(title=title)
    series = []
    if include_planned and planned_col in df.columns:
        series.append((planned_col, "Prévu"))
    if actual_col in df.columns:
        series.append((actual_col, "Réalisé"))
    return bar_chart_option(
        df,
        x_col=x_col,
        y_cols=series,
        title=title,
        y_name=y_name,
        stacked=False,
        colors=[PALETTE[1], PALETTE[0]] if len(series) == 2 else [PALETTE[0]],
        zoom=len(df) > 20,
    )


def build_category_breakdown_option(
    weekly_cat_df: pd.DataFrame,
    *,
    metric_label: str,
) -> Dict[str, Any]:
    """Stacked ECharts weekly bar chart broken down by sport category."""
    if weekly_cat_df.empty or "category" not in weekly_cat_df.columns:
        return base_option(title=f"Répartition par sport — {metric_label}")

    x_col = next((c for c in ("weekLabel", "weekStartDate", "period") if c in weekly_cat_df.columns), None)
    val_col = "value" if "value" in weekly_cat_df.columns else "metricValue"
    if not x_col or val_col not in weekly_cat_df.columns:
        return base_option(title=f"Répartition par sport — {metric_label}")

    piv = (
        weekly_cat_df.pivot_table(index=x_col, columns="category", values=val_col, aggfunc="sum", fill_value=0.0)
        .reset_index()
        .sort_values(x_col)
    )
    cats: List[str] = [c for c in piv.columns if c != x_col]
    colors = [SPORT_COLORS.get(str(c).upper(), PALETTE[i % len(PALETTE)]) for i, c in enumerate(cats)]
    return bar_chart_option(
        piv,
        x_col=x_col,
        y_cols=[(c, sport_label(str(c))) for c in cats],
        title=f"Répartition par type d'activité — {metric_label}",
        y_name=metric_label,
        stacked=True,
        colors=colors,
        zoom=len(piv) > 16,
    )
