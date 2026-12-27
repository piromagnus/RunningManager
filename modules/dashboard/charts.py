"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts builders for Dashboard (training load, PMC CTL/ATL/TSB, REDI/ACWR).
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from core.metrics.physiological import compute_ctl_atl_tsb, compute_redi_load_features
from core.ui.echarts import (
    PALETTE,
    base_option,
    dual_axis_chart_option,
    line_chart_option,
)


def build_training_load_option(daily_df: pd.DataFrame, metric_col: str, label: str) -> Dict[str, Any]:
    """Daily training load bars with acute (7d) and chronic (28d) overlays."""
    if daily_df.empty or metric_col not in daily_df.columns:
        return base_option(title=f"Charge — {label}")
    df = daily_df.sort_values("date").copy()
    acute_col = f"acute{metric_col[0].upper()}{metric_col[1:]}"
    chronic_col = f"chronic{metric_col[0].upper()}{metric_col[1:]}"
    left = [(metric_col, label, "bar")]
    right = []
    if acute_col in df.columns:
        right.append((acute_col, "Aigu (7j)", "line"))
    if chronic_col in df.columns:
        right.append((chronic_col, "Chronique (28j)", "line"))
    return dual_axis_chart_option(
        df,
        x_col="date",
        left_series=left,
        right_series=right,
        title=f"Charge d'entraînement — {label}",
        left_name=label,
        right_name="Moy. glissante",
    )


def build_pmc_option(daily_df: pd.DataFrame, load_col: str = "trimp") -> Dict[str, Any]:
    """Performance Management Chart (CTL Fitness, ATL Fatigue, TSB Form)."""
    if daily_df.empty or load_col not in daily_df.columns:
        return base_option(title="PMC — CTL / ATL / TSB")
    pmc = compute_ctl_atl_tsb(daily_df, load_col=load_col)
    return dual_axis_chart_option(
        pmc,
        x_col="date",
        left_series=[("ctl", "CTL (Fitness)", "line"), ("atl", "ATL (Fatigue)", "line")],
        right_series=[("tsb", "TSB (Forme)", "bar")],
        title="Fitness / Fatigue / Forme (CTL · ATL · TSB)",
        left_name="Charge EWMA",
        right_name="TSB",
    )


def build_redi_option(daily_df: pd.DataFrame, load_col: str = "trimp") -> Dict[str, Any]:
    """REDI slow/fast/balance chart."""
    if daily_df.empty or load_col not in daily_df.columns:
        return base_option(title="REDI")
    redi = compute_redi_load_features(daily_df, load_col=load_col, prefix="load")
    return line_chart_option(
        redi,
        x_col="date",
        y_cols=[
            ("loadRediSlow", "REDI lent"),
            ("loadRediFast", "REDI rapide"),
            ("loadRediBalance", "Balance REDI"),
        ],
        title="Ratios REDI (lent / rapide / balance)",
        x_name="Date",
        zoom=True,
        colors=[PALETTE[1], PALETTE[0], PALETTE[2]],
    )
