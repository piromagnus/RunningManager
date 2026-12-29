"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Dashboard page (< 150 lines): DuckDB daily load, PMC (CTL/ATL/TSB), REDI,
and dynamic slot tabs contributed by active analysis modules.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Optional

import pandas as pd
import streamlit as st

from core.sports import (
    build_filtered_out_sports_summary,
    build_sport_filtered_daily_metrics,
    resolve_series_sports,
)
from core.ui.components import render_kpi_row, render_slot_tabs, select_athlete, select_sports
from core.ui.echarts import build_filtered_sports_histogram_option, render_echarts
from modules.dashboard.charts import (
    build_pmc_option,
    build_redi_option,
    build_training_load_option,
)
from utils.formatting import fmt_decimal, fmt_km


def render_dashboard_page(api: Any) -> None:
    """Render the modular Dashboard page with sport & time filtering across all tabs."""
    st.title("Dashboard")
    athlete_id = select_athlete(api, key="dash_athlete_id")
    if not athlete_id:
        return

    raw_act_metrics = api.store.read_csv("activities_metrics.csv")
    ath_metrics = (
        raw_act_metrics[raw_act_metrics["athleteId"].astype(str) == str(athlete_id)].copy()
        if not raw_act_metrics.empty and "athleteId" in raw_act_metrics.columns
        else pd.DataFrame()
    )
    fallback_daily = api.store.read_csv("daily_metrics.csv")
    if not fallback_daily.empty and "athleteId" in fallback_daily.columns:
        fallback_daily = fallback_daily[fallback_daily["athleteId"].astype(str) == athlete_id].copy()

    if ath_metrics.empty and fallback_daily.empty:
        st.info("Aucune métrique quotidienne. Synchronisez vos activités ou recalculez les métriques.")
        return

    available_sports = resolve_series_sports(ath_metrics).tolist() if not ath_metrics.empty else []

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
        selected_sports = select_sports(
            api,
            available_sports,
            key="dash_sports",
            label="Sports inclus dans le Dashboard",
            module_id="dashboard",
        )

        if not ath_metrics.empty:
            full_daily_df = build_sport_filtered_daily_metrics(ath_metrics, selected_sports)
        else:
            full_daily_df = fallback_daily.copy()
            full_daily_df["date"] = full_daily_df["date"].astype(str)
            full_daily_df = full_daily_df.sort_values("date").reset_index(drop=True)

        today = dt.date.today()
        start_d: Optional[dt.date] = (
            (today - dt.timedelta(days=int(window_days))) if window_days < 9999 else None
        )
        end_d: dt.date = today
        start_iso = start_d.isoformat() if start_d is not None else None
        end_iso = end_d.isoformat()

        if full_daily_df.empty:
            view_df = full_daily_df
        elif start_iso is not None:
            view_df = full_daily_df[
                (full_daily_df["date"] >= start_iso) & (full_daily_df["date"] <= end_iso)
            ].copy()
        else:
            view_df = full_daily_df.copy()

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
            if view_df.empty:
                st.info("Aucune activité correspondant aux filtres (période / sports) sur cette fenêtre.")
                return
            render_echarts(build_training_load_option(view_df, metric_col, metric_lbl), height=340, key="dash_load")
            render_echarts(
                build_pmc_option(full_daily_df, load_col=metric_col, start_date=start_iso, end_date=end_iso),
                height=320,
                key="dash_pmc",
            )
            render_echarts(
                build_redi_option(full_daily_df, load_col=metric_col, start_date=start_iso, end_date=end_iso),
                height=280,
                key="dash_redi",
            )

        render_slot_tabs(
            api,
            base_tabs=[("⚡ Charge & Forme", _load_tab)],
            slot_name="dashboard.tabs",
            context={
                "athlete_id": athlete_id,
                "daily_df": view_df,
                "window_days": window_days,
                "start_date": start_d,
                "end_date": end_d,
                "selected_sports": selected_sports,
            },
        )

        if not ath_metrics.empty:
            filtered_out = build_filtered_out_sports_summary(
                ath_metrics,
                selected_sports,
                start_date=start_d,
                end_date=end_d,
            )
            if not filtered_out.empty:
                total_excl = int(filtered_out["count"].sum())
                total_h = round(float(filtered_out["hours"].sum()), 1)
                with st.expander(
                    f"Autres sports filtrés ({total_excl} séance(s) · {total_h} h hors sélection)",
                    expanded=False,
                ):
                    render_echarts(
                        build_filtered_sports_histogram_option(filtered_out),
                        height=210,
                        key="dash_filtered_sports_hist",
                    )

    _dashboard_body()
