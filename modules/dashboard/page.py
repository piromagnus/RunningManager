"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Dashboard page (< 150 lines): DuckDB daily load, PMC (CTL/ATL/TSB), REDI,
and dynamic slot tabs contributed by active analysis modules.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd
import streamlit as st

from core.ui.components import render_kpi_row, render_slot_tabs, select_athlete
from core.ui.echarts import render_echarts
from modules.dashboard.charts import (
    build_pmc_option,
    build_redi_option,
    build_training_load_option,
)
from utils.formatting import fmt_decimal, fmt_km


def render_dashboard_page(api: Any) -> None:
    """Render the modular Dashboard page."""
    st.title("Dashboard")
    athlete_id = select_athlete(api, key="dash_athlete_id")
    if not athlete_id:
        return

    daily_df = api.store.read_csv("daily_metrics.csv")
    if not daily_df.empty and "athleteId" in daily_df.columns:
        daily_df = daily_df[daily_df["athleteId"].astype(str) == athlete_id].copy()

    if daily_df.empty:
        st.info("Aucune métrique quotidienne. Synchronisez vos activités ou recalculez les métriques.")
        return

    daily_df["date"] = daily_df["date"].astype(str)
    daily_df = daily_df.sort_values("date").reset_index(drop=True)

    @st.fragment
    def _dashboard_body() -> None:
        c1, c2 = st.columns([2, 2])
        window_days = c1.selectbox(
            "Fenêtre",
            options=[30, 90, 180, 365, 9999],
            index=2,
            format_func=lambda d: "Tout l'historique" if d == 9999 else f"{d} derniers jours",
            key="dash_window",
        )
        metric_choice = c2.selectbox(
            "Métrique principale",
            options=[("trimp", "TRIMP"), ("distanceEqKm", "DistEq (km)"), ("distanceKm", "Distance (km)")],
            format_func=lambda x: x[1],
            key="dash_metric",
        )
        metric_col, metric_lbl = metric_choice
        api.telemetry.track_value_change(
            "dash_window", window_days, feature="dashboard.window_change", module_id="dashboard"
        )
        api.telemetry.track_value_change(
            "dash_metric", metric_col, feature="dashboard.metric_change", module_id="dashboard"
        )

        if window_days < 9999:
            cutoff = (dt.date.today() - dt.timedelta(days=window_days)).isoformat()
            view_df = daily_df[daily_df["date"] >= cutoff].copy()
            if view_df.empty:
                view_df = daily_df.tail(window_days).copy()
        else:
            view_df = daily_df

        render_kpi_row(
            [
                ("Jours couverts", str(len(view_df)), None),
                (
                    "Distance",
                    fmt_km(float(pd.to_numeric(view_df.get("distanceKm", 0), errors="coerce").fillna(0).sum())),
                    None,
                ),
                (
                    "DistEq",
                    fmt_km(float(pd.to_numeric(view_df.get("distanceEqKm", 0), errors="coerce").fillna(0).sum())),
                    None,
                ),
                (
                    "TRIMP",
                    fmt_decimal(float(pd.to_numeric(view_df.get("trimp", 0), errors="coerce").fillna(0).sum()), 1),
                    None,
                ),
            ]
        )

        def _load_tab() -> None:
            render_echarts(build_training_load_option(view_df, metric_col, metric_lbl), height=340, key="dash_load")
            render_echarts(build_pmc_option(view_df, load_col=metric_col), height=320, key="dash_pmc")
            render_echarts(build_redi_option(view_df, load_col=metric_col), height=280, key="dash_redi")

        render_slot_tabs(
            api,
            base_tabs=[("⚡ Charge & Forme", _load_tab)],
            slot_name="dashboard.tabs",
            context={"athlete_id": athlete_id, "daily_df": view_df, "window_days": window_days},
        )

    _dashboard_body()
