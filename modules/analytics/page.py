"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Analytics page (< 160 lines): Planned vs Actual (weekly/daily), sport category
breakdown in ECharts, and dynamic slot sections (e.g. HR zones).
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd
import streamlit as st

from core.ui.components import render_kpi_row, render_slot_sections, select_athlete
from core.ui.echarts import render_echarts
from modules.analytics.charts import (
    build_category_breakdown_option,
    build_planned_vs_actual_option,
)
from services.analytics_service import AnalyticsService
from utils.formatting import fmt_decimal, fmt_km


def render_analytics_page(api: Any) -> None:
    """Render Analytics page with ECharts visualizations and module slots."""
    st.title("Analytics")
    athlete_id = select_athlete(api, key="analytics_athlete_id")
    if not athlete_id:
        return

    svc = AnalyticsService(api.store)
    min_d, max_d = svc.activity_date_bounds(athlete_id)
    today = dt.date.today()
    default_end = max_d or today
    default_start = max(min_d or (default_end - dt.timedelta(days=90)), default_end - dt.timedelta(days=90))

    @st.fragment
    def _analytics_body() -> None:
        c1, c2, c3 = st.columns([2, 2, 2])
        start_d = c1.date_input("Début", value=default_start, key="ana_start")
        end_d = c2.date_input("Fin", value=default_end, key="ana_end")
        granularity = c3.radio("Agrégation", ["Semaine", "Jour"], horizontal=True, key="ana_gran")

        if start_d > end_d:
            st.warning("La date de début doit être antérieure à la date de fin.")
            return

        include_planned = api.registry.is_enabled("planner")
        if granularity == "Semaine":
            data_df = svc.weekly_range(athlete_id, start_d, end_d)
            x_col = "weekStartDate"
            p_dist, a_dist = "plannedDistanceKm", "actualDistanceKm"
            p_deq, a_deq = "plannedDistanceEqKm", "actualDistanceEqKm"
            p_trimp, a_trimp = "plannedTrimp", "actualTrimp"
        else:
            data_df = svc.daily_range(athlete_id, start_d, end_d)
            x_col = "date"
            p_dist, a_dist = "plannedDistanceKm", "actualDistanceKm"
            p_deq, a_deq = "plannedDistanceEqKm", "actualDistanceEqKm"
            p_trimp, a_trimp = "plannedTrimp", "actualTrimp"

        if data_df.empty:
            st.info("Aucune donnée sur cette période.")
            return

        data_df = data_df.copy()
        data_df[x_col] = data_df[x_col].astype(str)

        render_kpi_row(
            [
                (
                    "Distance réalisée",
                    fmt_km(float(pd.to_numeric(data_df.get(a_dist, 0), errors="coerce").fillna(0).sum())),
                    None,
                ),
                (
                    "DistEq réalisée",
                    fmt_km(float(pd.to_numeric(data_df.get(a_deq, 0), errors="coerce").fillna(0).sum())),
                    None,
                ),
                (
                    "TRIMP réalisé",
                    fmt_decimal(float(pd.to_numeric(data_df.get(a_trimp, 0), errors="coerce").fillna(0).sum()), 1),
                    None,
                ),
            ]
        )

        render_echarts(
            build_planned_vs_actual_option(
                data_df,
                x_col=x_col,
                planned_col=p_dist,
                actual_col=a_dist,
                title="Distance (km)",
                y_name="km",
                include_planned=include_planned,
            ),
            height=280,
            key="ana_dist",
        )
        render_echarts(
            build_planned_vs_actual_option(
                data_df,
                x_col=x_col,
                planned_col=p_deq,
                actual_col=a_deq,
                title="Distance équivalente (DistEq)",
                y_name="km-eq",
                include_planned=include_planned,
            ),
            height=300,
            key="ana_deq",
        )
        render_echarts(
            build_planned_vs_actual_option(
                data_df,
                x_col=x_col,
                planned_col=p_trimp,
                actual_col=a_trimp,
                title="Charge TRIMP",
                y_name="TRIMP",
                include_planned=include_planned,
            ),
            height=280,
            key="ana_trimp",
        )

        cat_metric = st.selectbox(
            "Métrique de répartition par sport",
            options=[("distanceEqKm", "DistEq (km)"), ("distanceKm", "Distance (km)"), ("trimp", "TRIMP")],
            format_func=lambda x: x[1],
            key="ana_cat_metric",
        )
        try:
            cat_weekly = svc.activity_category_weekly_breakdown(athlete_id, start_d, end_d, metric=cat_metric[0])
            render_echarts(
                build_category_breakdown_option(cat_weekly, metric_label=cat_metric[1]),
                height=300,
                key="ana_cat_bar",
            )
        except Exception as exc:
            st.warning(f"Répartition par catégorie indisponible : {exc}")

        render_slot_sections(
            api,
            "analytics.sections",
            {"athlete_id": athlete_id, "start_date": start_d, "end_date": end_d},
        )

    _analytics_body()
