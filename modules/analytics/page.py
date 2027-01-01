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

from core.sports import build_filtered_out_sports_summary, resolve_series_sports
from core.ui.components import render_kpi_row, render_slot_sections, select_athlete, select_sports
from core.ui.echarts import build_filtered_sports_histogram_option, render_echarts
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

    raw_metrics = api.store.read_csv("activities_metrics.csv")
    ath_metrics = (
        raw_metrics[raw_metrics["athleteId"].astype(str) == str(athlete_id)].copy()
        if not raw_metrics.empty and "athleteId" in raw_metrics.columns
        else pd.DataFrame()
    )
    available_sports = resolve_series_sports(ath_metrics).tolist() if not ath_metrics.empty else []

    @st.fragment
    def _analytics_body() -> None:
        c1, c2, c3 = st.columns([2, 2, 2])
        start_d = c1.date_input("Début", value=default_start, key="ana_start")
        end_d = c2.date_input("Fin", value=default_end, key="ana_end")
        granularity = c3.radio("Agrégation", ["Semaine", "Jour"], horizontal=True, key="ana_gran")
        api.telemetry.track_value_change(
            "ana_gran", granularity, feature="analytics.granularity_change", module_id="analytics"
        )
        selected_sports = select_sports(
            api,
            available_sports,
            key="ana_sports",
            label="Sports inclus dans les analytics",
            module_id="analytics",
        )

        if start_d > end_d:
            st.warning("La date de début doit être antérieure à la date de fin.")
            return

        include_planned = api.registry.is_enabled("planner")
        loader = svc.weekly_range if granularity == "Semaine" else svc.daily_range
        x_col = "weekStart" if granularity == "Semaine" else "date"

        def _load_metric(label: str) -> pd.DataFrame:
            df = loader(
                athlete_id=athlete_id,
                metric_label=label,
                selected_types=selected_sports,
                start_date=start_d,
                end_date=end_d,
            )
            if not df.empty and x_col in df.columns:
                df = df.copy()
                df[x_col] = pd.to_datetime(df[x_col], errors="coerce", format="mixed").dt.strftime("%Y-%m-%d")
            return df

        dist_df = _load_metric("Distance")
        deq_df = _load_metric("DistEq")
        trimp_df = _load_metric("Trimp")

        if dist_df.empty and deq_df.empty and trimp_df.empty:
            st.info("Aucune donnée sur cette période.")
            return

        render_kpi_row(
            [
                (
                    "Distance réalisée",
                    fmt_km(float(pd.to_numeric(dist_df.get("actual_value", 0), errors="coerce").fillna(0).sum())),
                    None,
                ),
                (
                    "DistEq réalisée",
                    fmt_km(float(pd.to_numeric(deq_df.get("actual_value", 0), errors="coerce").fillna(0).sum())),
                    None,
                ),
                (
                    "TRIMP réalisé",
                    fmt_decimal(
                        float(pd.to_numeric(trimp_df.get("actual_value", 0), errors="coerce").fillna(0).sum()), 1
                    ),
                    None,
                ),
            ]
        )

        render_echarts(
            build_planned_vs_actual_option(
                dist_df,
                x_col=x_col,
                planned_col="planned_value",
                actual_col="actual_value",
                title="Distance (km)",
                y_name="km",
                include_planned=include_planned,
            ),
            height=280,
            key="ana_dist",
        )
        render_echarts(
            build_planned_vs_actual_option(
                deq_df,
                x_col=x_col,
                planned_col="planned_value",
                actual_col="actual_value",
                title="Distance équivalente (DistEq)",
                y_name="km-eq",
                include_planned=include_planned,
            ),
            height=300,
            key="ana_deq",
        )
        render_echarts(
            build_planned_vs_actual_option(
                trimp_df,
                x_col=x_col,
                planned_col="planned_value",
                actual_col="actual_value",
                title="Charge TRIMP",
                y_name="TRIMP",
                include_planned=include_planned,
            ),
            height=280,
            key="ana_trimp",
        )

        cat_metric = st.selectbox(
            "Métrique de répartition par sport",
            options=[
                ("DistEq", "DistEq (km)"),
                ("Distance", "Distance (km)"),
                ("Trimp", "TRIMP"),
                ("Time", "Temps (h)"),
            ],
            format_func=lambda x: x[1],
            key="ana_cat_metric",
        )
        try:
            cat_weekly = svc.activity_category_weekly_breakdown(
                athlete_id=athlete_id,
                metric_label=cat_metric[0],
                selected_types=selected_sports,
                start_date=start_d,
                end_date=end_d,
            )
            render_echarts(
                build_category_breakdown_option(cat_weekly, metric_label=cat_metric[1]),
                height=300,
                key="ana_cat_bar",
            )
        except Exception as exc:
            st.warning(f"Répartition par catégorie indisponible : {exc}")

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
                expanded=True,
            ):
                render_echarts(
                    build_filtered_sports_histogram_option(filtered_out),
                    height=220,
                    key="ana_filtered_sports_hist",
                )
                st.dataframe(
                    filtered_out[["label", "count", "hours", "trimp"]].rename(
                        columns={"label": "Sport", "count": "Séances", "hours": "Heures", "trimp": "TRIMP"}
                    ),
                    width="stretch",
                    hide_index=True,
                )

        render_slot_sections(
            api,
            "analytics.sections",
            {
                "athlete_id": athlete_id,
                "start_date": start_d,
                "end_date": end_d,
                "selected_sports": selected_sports,
            },
        )

    _analytics_body()
