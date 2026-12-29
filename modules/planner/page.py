"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Planner page (< 220 lines): Weekly calendar, session CRUD (4 types + interval editor),
week templates save/apply, and navigation to Session & Session Creator.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import pandas as pd
import streamlit as st

from core.events import PlannedSessionChanged
from core.time import iso_week_end, iso_week_start
from core.ui.components import select_athlete
from persistence.repositories import PlannedSessionsRepo, ThresholdsRepo
from services.metrics_service import MetricsComputationService
from services.planner_service import PlannerService
from services.session_templates_service import SessionTemplatesService
from services.templates_service import TemplatesService
from ui.interval_editor import render_interval_editor
from utils.coercion import coerce_float, coerce_int
from utils.formatting import fmt_decimal, fmt_m
from widgets.week_view import render_week_view


def _clean_text(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val)
    return "" if s.strip().lower() in {"nan", "none"} else s


def render_planner_page(api: Any) -> None:
    """Render the weekly training Planner page."""
    st.title("Planner")
    athlete_id = select_athlete(api, key="planner_athlete_id")
    if not athlete_id:
        return

    sessions_repo = PlannedSessionsRepo(api.store)
    thresholds_repo = ThresholdsRepo(api.store)
    planner_svc = PlannerService(api.store)
    week_templates = TemplatesService(api.store)
    session_templates = SessionTemplatesService(api.store)
    metrics_svc = MetricsComputationService(api.store, config=api.config)

    week_anchor = st.session_state.get("planner_week_start") or iso_week_start(dt.date.today())
    nav1, nav2, nav3, nav4 = st.columns([1, 2, 1, 1.4])
    if nav1.button("← Semaine préc.", use_container_width=True):
        api.telemetry.track("planner.week_nav", "prev", module_id="planner", athlete_id=athlete_id)
        st.session_state["planner_week_start"] = week_anchor - dt.timedelta(days=7)
        st.rerun()
    week_end = iso_week_end(week_anchor)
    nav2.markdown(
        f"<div style='text-align:center;font-weight:700;padding-top:6px;'>"
        f"Semaine du {week_anchor.strftime('%d/%m/%Y')} au {week_end.strftime('%d/%m/%Y')}</div>",
        unsafe_allow_html=True,
    )
    if nav3.button("Semaine suiv. →", use_container_width=True):
        api.telemetry.track("planner.week_nav", "next", module_id="planner", athlete_id=athlete_id)
        st.session_state["planner_week_start"] = week_anchor + dt.timedelta(days=7)
        st.rerun()
    if nav4.button("Créer un modèle", use_container_width=True):
        api.telemetry.track("planner.week_nav", "open_creator", category="navigation", module_id="planner")
        st.switch_page(st.session_state["_page_map"]["session_creator"])

    # Week calendar view
    week_records, _df_in_week = render_week_view(
        athlete_id=athlete_id,
        week_start=dt.datetime.combine(week_anchor, dt.time.min),
        week_end=dt.datetime.combine(week_end, dt.time.min),
        sessions_repo=sessions_repo,
        planner=planner_svc,
        session_templates=session_templates,
        get_sessions_df_cached=lambda: sessions_repo.list(athleteId=athlete_id),
        get_session_templates_cached=lambda: api.store.read_csv("session_templates.csv"),
    )

    st.divider()
    tab_editor, tab_templates = st.tabs(["📝 Éditeur de séance", "📋 Modèles de semaine"])

    with tab_editor:
        edit_payload = st.session_state.get("planner_edit")
        if isinstance(edit_payload, dict) and edit_payload.get("mode") == "edit":
            edit_sid = edit_payload.get("plannedSessionId")
        else:
            edit_sid = st.session_state.get("planner_edit_sid")
        existing = sessions_repo.get(str(edit_sid)) if edit_sid else None
        create_date = (
            dt.date.fromisoformat(str(edit_payload["date"])[:10])
            if isinstance(edit_payload, dict)
            and edit_payload.get("mode") == "create"
            and edit_payload.get("date")
            else week_anchor
        )
        s_type = st.selectbox(
            "Type de séance",
            ["FUNDAMENTAL_ENDURANCE", "LONG_RUN", "INTERVAL_SIMPLE", "RACE"],
            index=(
                ["FUNDAMENTAL_ENDURANCE", "LONG_RUN", "INTERVAL_SIMPLE", "RACE"].index(str(existing.get("type")))
                if existing and existing.get("type") in {"FUNDAMENTAL_ENDURANCE", "LONG_RUN", "INTERVAL_SIMPLE", "RACE"}
                else 0
            ),
            key="pl_sess_type",
        )
        c1, c2, c3 = st.columns(3)
        raw_date = _clean_text(existing.get("date")) if existing else ""
        s_date = c1.date_input(
            "Date",
            value=(dt.date.fromisoformat(raw_date[:10]) if raw_date else create_date),
            key="pl_sess_date",
        )
        s_dur = c2.number_input(
            "Durée (min)",
            min_value=0,
            max_value=1440,
            value=coerce_int(coerce_float(existing.get("plannedDurationSec"), 3600.0) // 60, 60) if existing else 60,
            key="pl_sess_dur",
        )
        s_asc = c3.number_input(
            "D+ (m)",
            min_value=0,
            max_value=10000,
            value=coerce_int(existing.get("plannedAscentM"), 0) if existing else 0,
            key="pl_sess_asc",
        )
        s_dist = st.number_input(
            "Distance (km, 0 = auto)",
            min_value=0.0,
            max_value=300.0,
            value=max(0.0, coerce_float(existing.get("plannedDistanceKm"), 0.0)) if existing else 0.0,
            step=0.5,
            key="pl_sess_dist",
        )
        notes = st.text_area("Notes", value=_clean_text(existing.get("notes")) if existing else "", key="pl_notes")

        steps_json = _clean_text(existing.get("stepsJson")) if existing else ""
        if s_type == "INTERVAL_SIMPLE":
            th_df = thresholds_repo.list(athleteId=athlete_id)
            th_names = (
                th_df["name"].dropna().astype(str).tolist()
                if not th_df.empty and "name" in th_df.columns
                else []
            )
            try:
                parsed_steps = json.loads(steps_json) if steps_json else {}
                initial_steps = parsed_steps if isinstance(parsed_steps, dict) else {}
            except Exception:
                initial_steps = {}
            edited_steps = render_interval_editor("pl_int", initial_steps, th_names)
            steps_json = json.dumps(edited_steps, ensure_ascii=False)

        b_save, b_del, b_cancel = st.columns(3)
        if b_save.button("💾 Enregistrer la séance", type="primary", use_container_width=True):
            payload = {
                "athleteId": athlete_id,
                "date": s_date.isoformat(),
                "type": s_type,
                "plannedDistanceKm": s_dist if s_dist > 0 else "",
                "plannedDurationSec": int(s_dur) * 60,
                "plannedAscentM": int(s_asc),
                "notes": notes.strip(),
                "stepsJson": steps_json,
            }
            if existing:
                sessions_repo.update(str(edit_sid), {**existing, **payload})
            else:
                sessions_repo.create(payload)
            metrics_svc.recompute_planned_incremental(athlete_id, s_date)
            api.events.publish(PlannedSessionChanged(athlete_id=athlete_id, affected_date=s_date))
            api.telemetry.track(
                "planner.save_session",
                "update" if existing else "create",
                module_id="planner",
                athlete_id=athlete_id,
                metadata={"type": s_type, "date": s_date.isoformat()},
            )
            st.session_state.pop("planner_edit_sid", None)
            st.session_state.pop("planner_edit", None)
            st.success("Séance enregistrée.")
            st.rerun()
        if existing and b_del.button("🗑️ Supprimer", use_container_width=True):
            sessions_repo.delete(str(edit_sid))
            metrics_svc.recompute_planned_incremental(athlete_id, s_date)
            api.telemetry.track("planner.delete_session", "delete", module_id="planner", athlete_id=athlete_id)
            st.session_state.pop("planner_edit_sid", None)
            st.session_state.pop("planner_edit", None)
            st.success("Séance supprimée.")
            st.rerun()
        if existing and b_cancel.button("Annuler l'édition", use_container_width=True):
            api.telemetry.track("planner.cancel_edit", "click", module_id="planner", athlete_id=athlete_id)
            st.session_state.pop("planner_edit_sid", None)
            st.session_state.pop("planner_edit", None)
            st.rerun()

        # Quick apply from saved session template
        tpl_rows = session_templates.list(athlete_id)
        if tpl_rows:
            with st.expander("Appliquer un modèle de séance", expanded=False):
                tpl_map = {str(r.get("title") or r.get("templateId")): str(r["templateId"]) for r in tpl_rows}
                pick = st.selectbox("Modèle", list(tpl_map.keys()), key="pl_tpl_pick")
                if st.button("Insérer à cette date"):
                    session_templates.apply_to_calendar(tpl_map[pick], athlete_id, s_date)
                    metrics_svc.recompute_planned_incremental(athlete_id, s_date)
                    api.telemetry.track(
                        "planner.insert_template", "apply", module_id="planner", athlete_id=athlete_id
                    )
                    st.success("Modèle appliqué.")
                    st.rerun()

    with tab_templates:
        t1, t2 = st.columns(2)
        tpl_name = t1.text_input("Nom du modèle de semaine", key="wk_tpl_name")
        if t2.button("Sauvegarder cette semaine", use_container_width=True):
            if tpl_name.strip():
                week_templates.save_week_template(athlete_id, week_records, week_anchor, tpl_name.strip())
                api.telemetry.track(
                    "planner.save_week_template", "save", module_id="planner", athlete_id=athlete_id
                )
                st.success(f"Modèle « {tpl_name.strip()} » sauvegardé.")
                st.rerun()
        wt_rows = week_templates.list(athlete_id)
        if wt_rows:
            choices = {f"{r.get('name') or r['templateId']} ({r['templateId']})": str(r["templateId"]) for r in wt_rows}
            chosen_wt = st.selectbox("Appliquer un modèle de semaine", list(choices.keys()))
            if st.button("Appliquer à cette semaine"):
                week_templates.apply_week_template(athlete_id, choices[chosen_wt], week_anchor, sessions_repo)
                metrics_svc.recompute_planned_incremental(athlete_id, week_anchor)
                api.telemetry.track(
                    "planner.apply_week_template", "apply", module_id="planner", athlete_id=athlete_id
                )
                st.success("Modèle de semaine appliqué.")
                st.rerun()
        else:
            st.caption(f"Aucun modèle enregistré. ({fmt_decimal(0, 0)} · {fmt_m(0)})")
