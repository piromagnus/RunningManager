"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

UI Slots contributed by Race Pacing to Activity Detail (Replan + Pacing Comparison).
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.ui.echarts import render_echarts
from modules.race_pacing.charts import build_pacer_deltas_option
from services.pacer_service import PacerService


def render_replan_action_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.actions`: send activity route + pace to Race Pacing."""
    activity_id = str(ctx.get("activity_id") or "")
    detail = ctx.get("detail")
    ts_df = ctx.get("timeseries_df")

    can_replan = (
        isinstance(ts_df, pd.DataFrame)
        and len(ts_df) >= 2
        and {"lat", "lon", "elevationM"}.issubset(ts_df.columns)
        and any(c in ts_df.columns for c in ("paceKmh", "speed_km_h"))
    )
    if st.button(
        "Replanifier l'activité",
        disabled=not can_replan,
        key=f"rp_replan_{activity_id}",
        width="stretch",
        help="Charge la trace GPS, l'altitude et les allures réelles dans Race Pacing.",
    ):
        api.telemetry.track(
            "race_pacing.replan_activity",
            "click",
            category="navigation",
            module_id="race_pacing",
            metadata={"activity_id": activity_id},
        )
        st.session_state["race_pacing_replan_request"] = {
            "activity_id": activity_id,
            "activity_name": getattr(detail, "title", None) or f"Activité {activity_id}",
            "sport": ctx.get("sport") or "TRAIL_RUN",
            "timeseries_df": ts_df.copy(),
        }
        st.switch_page(st.session_state["_page_map"]["race_pacing"])


def render_pacing_comparison_tab_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.tabs`: link a race plan and compare segment deltas."""
    activity_id = str(ctx.get("activity_id") or "")
    pacer_svc = PacerService(api.store, api.config)
    linked_race_id = pacer_svc.get_linked_race_id(activity_id) if hasattr(pacer_svc, "get_linked_race_id") else None
    races = pacer_svc.list_races()

    if not linked_race_id:
        if races.empty:
            st.info("Aucune course enregistrée dans Race Pacing.")
            return
        opts = {f"{r['name']} ({r['raceId']})": str(r["raceId"]) for _, r in races.iterrows()}
        chosen = st.selectbox("Associer un plan de course", list(opts.keys()), key=f"rp_lk_{activity_id}")
        if st.button("🔗 Lier ce pacing", key=f"rp_lk_btn_{activity_id}"):
            pacer_svc.link_race_to_activity(activity_id, opts[chosen])
            api.telemetry.track(
                "race_pacing.link_pacing",
                "link",
                module_id="race_pacing",
                metadata={"activity_id": activity_id, "race_id": opts[chosen]},
            )
            st.success("Plan de course lié.")
            st.rerun()
        return

    c1, c2 = st.columns([4, 1])
    c1.caption(f"Plan de course lié : `{linked_race_id}`")
    if c2.button("Délier", key=f"rp_unlk_{activity_id}"):
        pacer_svc.unlink_race_from_activity(activity_id)
        api.telemetry.track(
            "race_pacing.unlink_pacing",
            "unlink",
            module_id="race_pacing",
            metadata={"activity_id": activity_id},
        )
        st.rerun()

    ts_df = ctx.get("timeseries_df")
    if not isinstance(ts_df, pd.DataFrame) or ts_df.empty:
        st.info("Trace détaillée requise pour comparer le pacing.")
        return

    try:
        comp = pacer_svc.compare_race_segments_with_activity(linked_race_id, activity_id, ts_df)
        if isinstance(comp, pd.DataFrame) and not comp.empty:
            render_echarts(build_pacer_deltas_option(comp), height=280, key=f"rp_del_{activity_id}")
            st.dataframe(comp, width="stretch", hide_index=True)
        else:
            st.info("Aucune comparaison disponible pour ce lien.")
    except Exception as exc:
        st.caption(f"Comparaison pacing indisponible : {exc}")
