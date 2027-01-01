"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Activity Detail page (< 190 lines): mobile-friendly back button, core KPIs,
collapsible actions/GPX export, ECharts timeseries + elevation + PyDeck GPS map,
and extensible action/tab slots for pluggable modules.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pydeck as pdk
import streamlit as st

from core.ingestion.metadata import ActivityMetadataService
from core.metrics import MetricsEngine
from core.sports import normalize_sport_type
from core.ui.components import render_back_button, render_kpi_row, render_slot_tabs
from core.ui.echarts import render_echarts
from modules.activities.charts import build_elevation_option, build_timeseries_option
from services.activity_detail_service import ActivityDetailService
from utils.formatting import fmt_decimal, fmt_km, fmt_m, format_duration
from utils.gpx_export import build_gpx_export


def _render_gps_map(ts_df: pd.DataFrame) -> None:
    if ts_df.empty or not {"lat", "lon"}.issubset(ts_df.columns):
        st.info("Aucune trace GPS exploitable pour cette activité.")
        return
    coords = ts_df[["lat", "lon"]].apply(pd.to_numeric, errors="coerce").dropna()
    coords = coords[coords["lat"].between(-90, 90) & coords["lon"].between(-180, 180)]
    if len(coords) < 2:
        st.info("Trace GPS insuffisante (< 2 points).")
        return
    path_data = [{"path": coords[["lon", "lat"]].values.tolist()}]
    layer = pdk.Layer(
        "PathLayer",
        data=path_data,
        get_path="path",
        get_color=[249, 115, 22],
        width_scale=4,
        width_min_pixels=3,
    )
    view = pdk.ViewState(
        latitude=float(coords["lat"].mean()),
        longitude=float(coords["lon"].mean()),
        zoom=12,
    )
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view), width="stretch")


def render_activity_detail_page(api: Any) -> None:
    """Render single activity detail view with dynamic module slots."""
    render_back_button("Activités", "activities", key="detail_back_activities")

    acts = api.store.read_csv("activities.csv")
    activity_id = st.session_state.get("selected_activity_id") or st.session_state.get("activity_detail_id")
    if not activity_id:
        if acts.empty:
            st.info("Aucune activité disponible.")
            return
        options = {
            f"{r.get('name') or 'Activité'} ({r['activityId']})": str(r["activityId"])
            for _, r in acts.head(100).iterrows()
        }
        chosen = st.selectbox("Choisir une activité", list(options.keys()))
        activity_id = options[chosen]
    activity_id = str(activity_id)

    athlete_id = None
    sport_type = ""
    if not acts.empty and "activityId" in acts.columns:
        match = acts[acts["activityId"].astype(str) == activity_id]
        if not match.empty:
            athlete_id = str(match.iloc[0].get("athleteId") or "") or None
            sport_type = str(match.iloc[0].get("sportType") or "")

    detail_svc = ActivityDetailService(api.store, api.config)
    try:
        detail = detail_svc.get_detail(athlete_id, activity_id)
    except Exception:
        st.error(f"Activité `{activity_id}` introuvable.")
        return

    ts_df = api.store.read_activity_dataset("timeseries", activity_id)
    metadata_svc = ActivityMetadataService(api.store)
    st.title(detail.title or f"Activité {activity_id}")
    date_label = detail.start_time.strftime("%d/%m/%Y %H:%M") if detail.start_time is not None else ""
    st.caption(" · ".join(p for p in [sport_type, date_label, f"ID `{activity_id}`"] if p))
    if detail.description:
        st.markdown(detail.description)

    # Propose remote Garmin title/description updates without overwriting local edits
    pending_prop = metadata_svc.get_pending_proposal(activity_id)
    if pending_prop is not None:
        with st.container(border=True):
            st.warning(f"Modification détectée sur **{pending_prop.source.capitalize()}** pour cette activité :")
            if pending_prop.proposed_name is not None:
                st.markdown(
                    f"- **Titre actuel** : {pending_prop.current_name or '—'}  \n"
                    f"- **Nouveau titre ({pending_prop.source})** : **{pending_prop.proposed_name}**"
                )
            if pending_prop.proposed_description is not None:
                st.markdown(
                    f"- **Description actuelle** : {pending_prop.current_description or '—'}  \n"
                    f"- **Nouvelle description ({pending_prop.source})** : {pending_prop.proposed_description}"
                )
            p_acc, p_keep = st.columns(2)
            if p_acc.button(
                "✅ Appliquer la modif distante",
                key=f"prop_acc_{activity_id}",
                type="primary",
                width="stretch",
            ):
                metadata_svc.accept_proposal(activity_id)
                api.telemetry.track(
                    "activity.accept_proposal",
                    "click",
                    module_id="activities",
                    athlete_id=athlete_id or "",
                    metadata={"activity_id": activity_id, "source": pending_prop.source},
                )
                st.toast("Titre / description mis à jour depuis la source distante.")
                st.rerun()
            if p_keep.button(
                "❌ Garder ma version",
                key=f"prop_keep_{activity_id}",
                width="stretch",
            ):
                metadata_svc.dismiss_proposal(activity_id)
                api.telemetry.track(
                    "activity.dismiss_proposal",
                    "click",
                    module_id="activities",
                    athlete_id=athlete_id or "",
                    metadata={"activity_id": activity_id, "source": pending_prop.source},
                )
                st.toast("Version locale conservée.")
                st.rerun()

    with st.expander("✏️ Modifier titre & description", expanded=False):
        with st.form(f"edit_meta_form_{activity_id}"):
            new_title = st.text_input("Titre", value=detail.title or "")
            new_desc = st.text_area("Description", value=detail.description or "", height=100)
            if st.form_submit_button("Enregistrer", type="primary", width="stretch"):
                try:
                    metadata_svc.save_local_edit(
                        activity_id,
                        title=new_title,
                        description=new_desc,
                        raw_detail=detail.raw_detail,
                    )
                    api.telemetry.track(
                        "activity.edit_metadata",
                        "save",
                        module_id="activities",
                        athlete_id=athlete_id or "",
                        metadata={"activity_id": activity_id, "has_desc": bool(new_desc.strip())},
                    )
                    st.success("Titre et description enregistrés (protégés lors des prochaines synchros).")
                    st.rerun()
                except Exception as exc:
                    api.telemetry.track(
                        "activity.edit_metadata",
                        "save",
                        category="error",
                        module_id="activities",
                        status="error",
                        metadata={"activity_id": activity_id, "error_type": type(exc).__name__},
                    )
                    st.error(f"Impossible d'enregistrer : {exc}")

    s = detail.summary
    render_kpi_row(
        [
            ("Distance", fmt_km(s.distance_km or 0.0), None),
            ("Dénivelé +", fmt_m(s.ascent_m or 0.0), None),
            ("Durée", format_duration(int(s.moving_sec or s.elapsed_sec or 0)), None),
            ("FC moyenne", f"{fmt_decimal(s.avg_hr, 0)} bpm" if s.avg_hr else "—", None),
            ("TRIMP", fmt_decimal(s.trimp, 1) if s.trimp is not None else "—", None),
        ]
    )

    # Collapsible action drawer keeps KPIs + tabs + charts immediately visible on phones
    sport_norm = normalize_sport_type(sport_type)
    ctx = {"activity_id": activity_id, "detail": detail, "timeseries_df": ts_df, "sport": sport_norm}
    action_contribs = api.registry.slots_for("activity.detail.actions")
    with st.expander("Actions & Export (GPX, Recalcul, Lien, Replan)", expanded=False):
        cols = st.columns(2 + len(action_contribs))
        if cols[0].button("Recalculer métriques", key=f"det_rec_{activity_id}", width="stretch"):
            with api.telemetry.measure(
                "activity.recompute_metrics",
                "recompute",
                module_id="activities",
                athlete_id=detail.athlete_id,
                metadata={"activity_id": activity_id},
            ):
                MetricsEngine(api).recompute_for_activities([activity_id], athlete_id=detail.athlete_id)
            st.success("Métriques recalculées.")
            st.rerun()

        gpx_bytes = (
            build_gpx_export(ts_df, name=detail.title or f"activity-{activity_id}") if not ts_df.empty else None
        )
        if gpx_bytes:
            if cols[1].download_button(
                "Exporter GPX",
                data=gpx_bytes,
                file_name=f"activity-{activity_id}.gpx",
                mime="application/gpx+xml",
                width="stretch",
            ):
                api.telemetry.track(
                    "activity.export_gpx",
                    "export",
                    module_id="activities",
                    athlete_id=detail.athlete_id,
                    metadata={"activity_id": activity_id, "bytes": len(gpx_bytes)},
                )
        else:
            cols[1].button("Exporter GPX", disabled=True, width="stretch")

        for col, contrib in zip(cols[2:], action_contribs):
            with col:
                contrib.render(api, ctx)

    # Tabs: Core Timeseries & Map + dynamic module tabs (planner, race_pacing, hr_zones, speed_profile)
    def _render_overview_tab() -> None:
        if ts_df.empty:
            st.info("Aucune série temporelle enregistrée pour cette activité.")
            return
        render_echarts(build_timeseries_option(ts_df), height=320, key=f"ts_{activity_id}")
        render_echarts(build_elevation_option(ts_df, sport=sport_norm), height=260, key=f"el_{activity_id}")
        with st.expander("🗺️ Carte GPS", expanded=False):
            _render_gps_map(ts_df)

    render_slot_tabs(
        api,
        base_tabs=[("📈 Séries & Carte", _render_overview_tab)],
        slot_name="activity.detail.tabs",
        context=ctx,
    )
