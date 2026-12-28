"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Planner sub-views: Session Detail and Session Template Creator (< 140 lines total).
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from core.ui.components import select_athlete
from persistence.repositories import PlannedSessionsRepo
from services.interval_utils import describe_action, normalize_steps
from services.session_templates_service import SessionTemplatesService


def render_session_detail_page(api: Any) -> None:
    """Render planned Session details."""
    st.title("Détail de la séance")
    repo = PlannedSessionsRepo(api.store)
    sid = st.session_state.get("session_view_sid")
    if not sid:
        st.warning("Aucune séance sélectionnée.")
        if st.button("← Retour au Planner"):
            st.switch_page(st.session_state["_page_map"]["planner"])
        return

    row = repo.get(str(sid))
    if not row:
        st.error("Séance introuvable.")
        return

    c1, c2 = st.columns([1, 1])
    if c1.button("← Retour au Planner"):
        st.switch_page(st.session_state["_page_map"]["planner"])
    if c2.button("✏️ Éditer dans le Planner", type="primary"):
        api.telemetry.track("planner.edit_session_jump", "click", category="navigation", module_id="planner")
        st.session_state["planner_edit_sid"] = str(sid)
        st.switch_page(st.session_state["_page_map"]["planner"])

    st.subheader("Vue d'ensemble")
    st.json({k: v for k, v in row.items() if k != "stepsJson"})

    raw_steps = row.get("stepsJson")
    if raw_steps:
        try:
            steps = normalize_steps(json.loads(str(raw_steps)))
            st.subheader("Blocs d'intervalles")
            for idx, loop in enumerate(steps.get("loops", []), start=1):
                st.write(f"Boucle {idx} × {loop.get('repeats', 1)} : {describe_action(loop)}")
        except Exception:
            st.caption("Format d'intervalles brut :")
            st.code(str(raw_steps), language="json")


def render_session_creator_page(api: Any) -> None:
    """Render Session Template Creator (CRUD reusable session templates)."""
    st.title("Créateur de modèles de séances")
    if st.button("↩︎ Retour au Planner"):
        st.switch_page(st.session_state["_page_map"]["planner"])

    athlete_id = select_athlete(api, key="sc_athlete_id")
    if not athlete_id:
        return

    svc = SessionTemplatesService(api.store)
    with st.form("create_session_tpl", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        title = c1.text_input("Titre du modèle")
        base_type = c2.selectbox("Type", ["FUNDAMENTAL_ENDURANCE", "LONG_RUN", "INTERVAL_SIMPLE", "RACE"])
        dur_min = c3.number_input("Durée par défaut (min)", 5, 600, 60)
        c4, c5 = st.columns(2)
        dist_km = c4.number_input("Distance (km, 0 = auto)", 0.0, 200.0, 0.0, step=0.5)
        asc_m = c5.number_input("D+ (m)", 0, 5000, 0)
        notes = st.text_area("Notes")
        if st.form_submit_button("Enregistrer le modèle", type="primary"):
            if not title.strip():
                st.error("Le titre est requis.")
            else:
                svc.create(
                    athlete_id=athlete_id,
                    title=title.strip(),
                    base_type=base_type,
                    payload={
                        "plannedDurationSec": int(dur_min) * 60,
                        "plannedDistanceKm": dist_km if dist_km > 0 else "",
                        "plannedAscentM": int(asc_m),
                        "notes": notes.strip(),
                    },
                )
                api.telemetry.track(
                    "planner.create_template",
                    "submit",
                    module_id="planner",
                    athlete_id=athlete_id,
                    metadata={"base_type": base_type},
                )
                st.success(f"Modèle « {title.strip()} » enregistré.")
                st.rerun()

    existing = svc.list(athlete_id)
    if not existing:
        st.info("Aucun modèle de séance pour cet athlète.")
    else:
        st.subheader("Modèles existants")
        st.dataframe(existing, use_container_width=True, hide_index=True)
