"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

UI Slots contributed by the Planner module to Activities & Activity Detail.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict

import pandas as pd
import streamlit as st

from persistence.repositories import PlannedSessionsRepo
from services.interval_comparison_service import IntervalComparisonService
from services.linking_service import LinkingService


def render_unlinked_sessions_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activities.footer`: show unlinked planned sessions."""
    athlete_id = ctx.get("athlete_id")
    if not athlete_id:
        return
    link_svc = LinkingService(api.store)
    unlinked = link_svc.available_planned_sessions(athlete_id)
    if unlinked is None or unlinked.empty:
        return
    st.dataframe(unlinked.head(20), use_container_width=True, hide_index=True)


def render_activity_link_action_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.actions`: link activity to a planned session with RPE."""
    activity_id = str(ctx.get("activity_id") or "")
    detail = ctx.get("detail")
    if not activity_id or detail is None:
        return
    if getattr(detail, "planned_session_id", None):
        st.caption(f"Séance liée : `{detail.planned_session_id[:8]}`")
        return

    with st.popover("Associer une séance", use_container_width=True):
        link_svc = LinkingService(api.store)
        planned = PlannedSessionsRepo(api.store).list(athleteId=detail.athlete_id)
        if planned.empty:
            st.info("Aucune séance planifiée.")
            return
        opts = {
            f"{r.get('date')} · {r.get('type')} ({r['plannedSessionId'][:8]})": str(r["plannedSessionId"])
            for _, r in planned.head(30).iterrows()
        }
        chosen = st.selectbox("Séance", list(opts.keys()), key=f"lk_sess_{activity_id}")
        rpe = st.slider("RPE", 1, 10, 6, key=f"lk_rpe_{activity_id}")
        if st.button("Valider l'association", type="primary", key=f"lk_ok_{activity_id}"):
            link_svc.create_link(detail.athlete_id, activity_id, opts[chosen], rpe=rpe)
            api.telemetry.track(
                "planner.link_activity",
                "link",
                module_id="planner",
                athlete_id=detail.athlete_id,
                metadata={"activity_id": activity_id, "rpe": int(rpe)},
            )
            st.success("Séance associée.")
            st.rerun()


def render_activity_intervals_tab_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.tabs`: Planned vs Actual interval comparison."""
    activity_id = str(ctx.get("activity_id") or "")
    detail = ctx.get("detail")
    sid = getattr(detail, "planned_session_id", None) if detail else None
    if not sid:
        st.info("Associez une séance d'intervalles pour comparer Prévu vs Réalisé.")
        return
    try:
        planned_row = PlannedSessionsRepo(api.store).get(str(sid))
        if not planned_row:
            st.info("Séance planifiée associée introuvable.")
            return
        comp = IntervalComparisonService(api.store, api.config).compare(activity_id, planned_row)
        if not comp:
            st.info("Aucune comparaison d'intervalles disponible.")
            return
        rows = [asdict(m) for m in comp]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.caption(f"Comparaison intervalles indisponible : {exc}")
