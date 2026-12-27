"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Slot renderers and EventBus hook for the pluggable Speed Profile module.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.events import DomainEvent, MetricsRecomputed
from core.metrics.physiological import add_hr_reserve, estimate_hrr_duration_envelope
from core.ui.echarts import render_echarts, scatter_chart_option
from modules.speed_profile.charts import build_hr_vs_speed_option, build_speed_profile_curve_option
from services.speed_profile_service import SpeedProfileService


def render_activity_speed_profile_tab(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.tabs`: speed profile curve and HR/speed scatter."""
    activity_id = str(ctx.get("activity_id") or "")
    ts_df = ctx.get("timeseries_df")
    if not activity_id:
        return

    prof_df = api.store.read_activity_dataset("speed_profil", activity_id)
    mts_df = api.store.read_activity_dataset("metrics_ts", activity_id)

    if not prof_df.empty:
        render_echarts(build_speed_profile_curve_option(prof_df), height=300, key=f"sp_cur_{activity_id}")
    else:
        st.caption("Profil de vitesse maximale non encore calculé pour cette activité.")

    scatter_src = mts_df if not mts_df.empty else (ts_df if isinstance(ts_df, pd.DataFrame) else pd.DataFrame())
    if not scatter_src.empty:
        render_echarts(build_hr_vs_speed_option(scatter_src), height=320, key=f"sp_hr_{activity_id}")


def render_dashboard_speed_profile_tab(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `dashboard.tabs`: multi-activity HR vs Speed & HRR endurance envelope."""
    athlete_id = ctx.get("athlete_id")
    if not athlete_id:
        return
    acts = api.store.read_csv("activities.csv")
    if acts.empty:
        st.info("Aucune activité disponible.")
        return
    if "athleteId" in acts.columns:
        acts = acts[acts["athleteId"].astype(str) == str(athlete_id)].copy()

    # Compute average speed for scatter
    acts["speedKmh"] = pd.to_numeric(acts.get("distanceKm"), errors="coerce") / (
        pd.to_numeric(acts.get("movingSec"), errors="coerce").replace(0, pd.NA) / 3600.0
    )
    render_echarts(build_hr_vs_speed_option(acts), height=320, key="dash_sp_scatter")

    # HRR vs Duration endurance cloud (powered by core.metrics.physiological!)
    ath_df = api.store.read_csv("athlete.csv")
    hr_rest, hr_max = 55.0, 195.0
    if not ath_df.empty and "athleteId" in ath_df.columns:
        row = ath_df[ath_df["athleteId"].astype(str) == str(athlete_id)]
        if not row.empty:
            hr_rest = float(pd.to_numeric(row.iloc[0].get("hrRest"), errors="coerce") or 55.0)
            hr_max = float(pd.to_numeric(row.iloc[0].get("hrMax"), errors="coerce") or 195.0)
    with_hrr = add_hr_reserve(acts, hr_rest=hr_rest, hr_max=hr_max)
    with_hrr["durationMin"] = pd.to_numeric(with_hrr.get("movingSec"), errors="coerce") / 60.0
    if "hrReserveRatio" in with_hrr.columns and with_hrr["hrReserveRatio"].notna().any():
        render_echarts(
            scatter_chart_option(
                with_hrr,
                x_col="durationMin",
                y_col="hrReserveRatio",
                group_col="sportType" if "sportType" in with_hrr.columns else None,
                title="Endurance cardiaque (%HRR vs Durée)",
                x_name="Durée (min)",
                y_name="%HRR",
            ),
            height=300,
            key="dash_hrr_dur",
        )
        env = estimate_hrr_duration_envelope(acts, hr_rest=hr_rest, hr_max=hr_max, categories=None)
        if not env.empty:
            with st.expander("Enveloppe observée HRR vs Durée", expanded=False):
                st.dataframe(env, use_container_width=True, hide_index=True)


def on_metrics_recomputed(api: Any, event: DomainEvent) -> None:
    """EventBus hook: compute speed profiles only when speed_profile module is enabled."""
    if not isinstance(event, MetricsRecomputed) or not event.activity_ids:
        return
    try:
        svc = SpeedProfileService(api.store, api.config)
        for aid in event.activity_ids:
            if hasattr(svc, "compute_and_save_speed_profile"):
                svc.compute_and_save_speed_profile(aid)
    except Exception:
        pass
