"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Slot renderers and EventBus hook for the pluggable HR Zones (GMM) module.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.events import DomainEvent, MetricsRecomputed
from core.sports import normalize_sport_list, resolve_series_sports
from core.ui.echarts import render_echarts
from modules.hr_zones.charts import (
    build_activity_zones_option,
    build_weekly_zones_stacked_option,
    build_zone_borders_evolution_option,
)
from services.hr_zones_service import HrZonesService
from services.timeseries_service import TimeseriesService

LOGGER = logging.getLogger(__name__)


def _make_hr_service(api: Any) -> HrZonesService:
    return HrZonesService(storage=api.store, ts_service=TimeseriesService(api.config, storage=api.store))


def render_activity_hr_zones_tab(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.tabs`: display GMM HR zones for the selected activity."""
    activity_id = str(ctx.get("activity_id") or "")
    if not activity_id:
        return
    zones_df = api.store.read_activity_dataset("hr_zones", activity_id)
    if zones_df.empty:
        try:
            res = _make_hr_service(api).get_or_compute_zones(activity_id)
            if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], pd.DataFrame):
                zones_df = res[1]
        except Exception:
            zones_df = pd.DataFrame()
    if zones_df.empty:
        st.info("Zones HR (GMM) non disponibles pour cette activité.")
        return
    render_echarts(build_activity_zones_option(zones_df), height=300, key=f"hrz_act_{activity_id}")
    st.dataframe(zones_df, width="stretch", hide_index=True)


def filter_dashboard_hr_zones_df(
    metrics_df: pd.DataFrame,
    *,
    athlete_id: str,
    start_date: Any = None,
    end_date: Any = None,
    selected_sports: Any = None,
) -> pd.DataFrame:
    """Filter activities_metrics by athlete, Dashboard time window, and selected sports."""
    if metrics_df.empty or "athleteId" not in metrics_df.columns:
        return pd.DataFrame()
    sub = metrics_df[metrics_df["athleteId"].astype(str) == str(athlete_id)].copy()
    if sub.empty:
        return sub
    if selected_sports is not None:
        allowed = set(normalize_sport_list(selected_sports))
        sub = sub[resolve_series_sports(sub).isin(allowed)]
    if not sub.empty and (start_date is not None or end_date is not None) and "startDate" in sub.columns:
        dts = pd.to_datetime(sub["startDate"], errors="coerce", format="mixed").dt.normalize()
        if start_date is not None:
            sub = sub[dts >= pd.Timestamp(start_date)]
            dts = dts.loc[sub.index]
        if end_date is not None:
            sub = sub[dts <= pd.Timestamp(end_date)]
    return sub


def render_dashboard_hr_zones_tab(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `dashboard.tabs`: border & speed evolution across HR zones (time & sport filtered)."""
    athlete_id = ctx.get("athlete_id")
    if not athlete_id:
        return
    metrics_df = api.store.read_csv("activities_metrics.csv")
    sub = filter_dashboard_hr_zones_df(
        metrics_df,
        athlete_id=str(athlete_id),
        start_date=ctx.get("start_date"),
        end_date=ctx.get("end_date"),
        selected_sports=ctx.get("selected_sports"),
    )
    border_cols = [
        c
        for c in ("hrZone_z1_upper", "hrZone_z2_upper", "hrZone_z3_upper", "hrZone_z4_upper")
        if c in sub.columns
    ]
    if sub.empty or not border_cols:
        st.info("Aucune frontière de zone HR enregistrée sur cette période / sélection de sports.")
        return
    sub = sub.dropna(subset=border_cols, how="all")
    if sub.empty:
        st.info("Aucune frontière de zone HR calculée sur cette période / sélection de sports.")
        return
    render_echarts(build_zone_borders_evolution_option(sub), height=320, key="dash_hrz_borders")


def render_analytics_hr_zones_section(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `analytics.sections`: weekly time spent per HR zone."""
    athlete_id = ctx.get("athlete_id")
    start_d = ctx.get("start_date")
    end_d = ctx.get("end_date")
    if not athlete_id or not start_d or not end_d:
        return
    selected_sports = ctx.get("selected_sports")
    cats = normalize_sport_list(selected_sports) if selected_sports is not None else None
    try:
        weekly = _make_hr_service(api).build_weekly_zone_data(athlete_id, start_d, end_d, categories=cats)
    except Exception:
        weekly = pd.DataFrame()
    if weekly is None or weekly.empty:
        st.caption("Aucune donnée de zones HR sur cette période.")
        return
    render_echarts(build_weekly_zones_stacked_option(weekly), height=300, key="ana_hrz_weekly")


def on_metrics_recomputed(api: Any, event: DomainEvent) -> None:
    """EventBus hook: backfill HR zone borders only when hr_zones module is enabled."""
    if not isinstance(event, MetricsRecomputed) or not event.athlete_id:
        return
    try:
        svc = _make_hr_service(api)
        if event.activity_ids:
            for aid in event.activity_ids:
                svc.get_or_compute_zones(aid)
    except Exception:
        LOGGER.exception("Could not refresh HR zones after a metrics recompute")
