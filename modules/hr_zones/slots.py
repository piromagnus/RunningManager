"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Slot renderers and EventBus hook for the pluggable HR Zones (GMM) module.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.events import DomainEvent, MetricsRecomputed
from core.ui.echarts import render_echarts
from modules.hr_zones.charts import (
    build_activity_zones_option,
    build_weekly_zones_stacked_option,
    build_zone_borders_evolution_option,
)
from services.hr_zones_service import HrZonesService


def render_activity_hr_zones_tab(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.tabs`: display GMM HR zones for the selected activity."""
    activity_id = str(ctx.get("activity_id") or "")
    if not activity_id:
        return
    zones_df = api.store.read_activity_dataset("hr_zones", activity_id)
    if zones_df.empty:
        try:
            svc = HrZonesService(api.store, api.config)
            summary = svc.get_or_compute_zones(activity_id)
            if isinstance(summary, pd.DataFrame):
                zones_df = summary
        except Exception:
            zones_df = pd.DataFrame()
    if zones_df.empty:
        st.info("Zones HR (GMM) non disponibles pour cette activité.")
        return
    render_echarts(build_activity_zones_option(zones_df), height=300, key=f"hrz_act_{activity_id}")
    st.dataframe(zones_df, use_container_width=True, hide_index=True)


def render_dashboard_hr_zones_tab(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `dashboard.tabs`: border & speed evolution across HR zones."""
    athlete_id = ctx.get("athlete_id")
    if not athlete_id:
        return
    try:
        svc = HrZonesService(api.store, api.config)
        borders_df = svc.load_zone_borders(athlete_id) if hasattr(svc, "load_zone_borders") else pd.DataFrame()
    except Exception:
        borders_df = pd.DataFrame()
    if borders_df.empty:
        st.info("Aucune frontière de zone HR enregistrée pour cet athlète.")
        return
    render_echarts(build_zone_borders_evolution_option(borders_df), height=320, key="dash_hrz_borders")


def render_analytics_hr_zones_section(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `analytics.sections`: weekly time spent per HR zone."""
    athlete_id = ctx.get("athlete_id")
    start_d = ctx.get("start_date")
    end_d = ctx.get("end_date")
    if not athlete_id or not start_d or not end_d:
        return
    try:
        svc = HrZonesService(api.store, api.config)
        weekly = (
            svc.weekly_zone_time(athlete_id, start_d, end_d) if hasattr(svc, "weekly_zone_time") else pd.DataFrame()
        )
    except Exception:
        weekly = pd.DataFrame()
    if weekly.empty:
        st.caption("Aucune donnée de zones HR sur cette période.")
        return
    render_echarts(build_weekly_zones_stacked_option(weekly), height=300, key="ana_hrz_weekly")


def on_metrics_recomputed(api: Any, event: DomainEvent) -> None:
    """EventBus hook: backfill HR zone borders only when hr_zones module is enabled."""
    if not isinstance(event, MetricsRecomputed) or not event.athlete_id:
        return
    try:
        svc = HrZonesService(api.store, api.config)
        if event.activity_ids:
            for aid in event.activity_ids:
                svc.get_or_compute_zones(aid)
    except Exception:
        pass
