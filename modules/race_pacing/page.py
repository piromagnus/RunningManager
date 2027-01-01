"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Race Pacing page (< 220 lines): Load/save races, upload GPX (trkpt/rtept),
replan handoff from an activity, aid stations, segmentation, pace editor,
and ECharts course profile.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.metrics.climb_segmentation import CLIMB_SPORTS
from core.sports import sport_label
from core.ui.components import render_kpi_row
from core.ui.echarts import render_echarts
from modules.race_pacing.charts import build_pacer_elevation_option
from services.pacer_service import PacerService
from utils.formatting import fmt_km, fmt_m, format_duration
from utils.gpx_parser import parse_gpx_to_timeseries

_RP_SPORT_OPTIONS = ["TRAIL_RUN", "HIKE", "BACKCOUNTRY_SKI", "RIDE"]


def _handle_replan_handoff(pacer_svc: PacerService) -> None:
    req = st.session_state.pop("race_pacing_replan_request", None)
    if not req:
        return
    ts_df = req.get("timeseries_df")
    if not isinstance(ts_df, pd.DataFrame) or ts_df.empty:
        st.error("Impossible de replanifier : aucune trace détaillée.")
        return
    if not {"lat", "lon", "elevationM"}.issubset(ts_df.columns):
        st.error("Impossible de replanifier : GPS et altitude requis.")
        return
    sport = str(req.get("sport") or "TRAIL_RUN")
    if sport not in CLIMB_SPORTS:
        sport = "TRAIL_RUN"
    route_metrics = pacer_svc.preprocess_timeseries_for_pacing(ts_df)
    segments = pacer_svc.segment_activity_with_actual_pace(route_metrics, sport=sport)
    if segments.empty:
        st.error("Aucune allure historique exploitable pour la replanification.")
        return
    aid = str(req.get("activity_id") or "")
    name = str(req.get("activity_name") or f"Activité {aid}")
    st.session_state["rp_race_id"] = None
    st.session_state["rp_race_name"] = f"Replan - {name}"
    st.session_state["rp_sport"] = sport
    st.session_state["rp_metrics"] = route_metrics
    st.session_state["rp_segments"] = segments
    st.session_state["rp_aid_km"] = []
    st.session_state["rp_replan_source_id"] = aid
    st.success(f"Trace « {name} » chargée et segmentée avec les allures réelles.")


def render_race_pacing_page(api: Any) -> None:
    """Render Race Pacing planner page."""
    st.title("Race Pacing")
    pacer_svc = PacerService(api.store, api.config)
    _handle_replan_handoff(pacer_svc)

    # Load existing race or upload GPX
    c_load, c_up = st.columns(2)
    races_df = pacer_svc.list_races()
    with c_load:
        if not races_df.empty and "raceId" in races_df.columns:
            opts = ["--- Nouvelle course ---"] + [f"{r['name']} ({r['raceId']})" for _, r in races_df.iterrows()]
            idx = st.selectbox("Charger une course", range(len(opts)), format_func=lambda i: opts[i])
            if idx > 0:
                rid = opts[idx].split("(")[-1].rstrip(")")
                if rid != st.session_state.get("rp_race_id"):
                    loaded = pacer_svc.load_race(rid)
                    if loaded:
                        name, aid_km, segs, _aid_times = loaded
                        st.session_state["rp_race_id"] = rid
                        st.session_state["rp_race_name"] = name
                        st.session_state["rp_aid_km"] = aid_km
                        st.session_state["rp_segments"] = segs
                        st.session_state.pop("rp_replan_source_id", None)
                        api.telemetry.track(
                            "race_pacing.load_race",
                            "load",
                            module_id="race_pacing",
                            metadata={"race_id": rid},
                        )
    with c_up:
        rp_sport = st.selectbox(
            "Discipline (granularité de segmentation)",
            _RP_SPORT_OPTIONS,
            index=_RP_SPORT_OPTIONS.index(st.session_state.get("rp_sport", "TRAIL_RUN"))
            if st.session_state.get("rp_sport") in _RP_SPORT_OPTIONS
            else 0,
            format_func=sport_label,
            key="rp_sport_select",
        )
        st.session_state["rp_sport"] = rp_sport
        gpx_file = st.file_uploader("Charger un GPX (trace ou itinéraire)", type=["gpx"], key="rp_gpx")
        if gpx_file is not None and st.button("Segmenter le parcours", type="primary"):
            with api.telemetry.measure("race_pacing.segment_gpx", "segment", module_id="race_pacing") as meta:
                ts = parse_gpx_to_timeseries(gpx_file.getvalue())
                if ts is None or ts.empty:
                    meta["valid"] = False
                    st.error(
                        "Fichier GPX invalide ou incomplet (vérifiez qu'il contient une trace "
                        "ou un itinéraire d'au moins 100 points)."
                    )
                else:
                    metrics_df = pacer_svc.preprocess_timeseries_for_pacing(ts)
                    segs = pacer_svc.segment_course(metrics_df, aid_stations_km=[], sport=rp_sport)
                    meta["valid"] = True
                    meta["segments"] = len(segs)
                    meta["sport"] = rp_sport
                    st.session_state["rp_race_id"] = None
                    st.session_state["rp_race_name"] = gpx_file.name.rsplit(".", 1)[0]
                    st.session_state["rp_metrics"] = metrics_df
                    st.session_state["rp_segments"] = segs
                    st.session_state["rp_aid_km"] = []
                    st.session_state.pop("rp_replan_source_id", None)

    metrics_df = st.session_state.get("rp_metrics")
    segments_df = st.session_state.get("rp_segments")
    if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
        render_echarts(
            build_pacer_elevation_option(
                metrics_df,
                segments_df=segments_df if isinstance(segments_df, pd.DataFrame) else None,
                aid_stations_km=st.session_state.get("rp_aid_km", []),
            ),
            height=290,
            key="rp_elev",
        )

    if not isinstance(segments_df, pd.DataFrame) or segments_df.empty:
        st.info("Importez un fichier GPX ou sélectionnez une course enregistrée.")
        return

    race_name = st.text_input("Nom de la course", value=str(st.session_state.get("rp_race_name") or "Course"))
    aid_raw = st.text_input(
        "Ravitaillements (km séparés par des virgules)",
        value=", ".join(str(x) for x in st.session_state.get("rp_aid_km", [])),
    )
    if st.button("Appliquer les ravitaillements") and isinstance(metrics_df, pd.DataFrame):
        try:
            sep = ";" if ";" in aid_raw else ","
            aids = []
            for raw_tok in aid_raw.split(sep):
                tok = raw_tok.strip().replace(",", ".") if sep == ";" else raw_tok.strip()
                if not tok:
                    continue
                val = float(tok)
                if val < 0:
                    raise ValueError(f"distance négative : {tok}")
                aids.append(val)
        except ValueError as exc:
            st.error(f"Ravitaillements invalides ({exc}). Saisissez des km numériques séparés par des virgules.")
        else:
            st.session_state["rp_aid_km"] = aids
            st.session_state["rp_segments"] = pacer_svc.segment_course(
                metrics_df,
                aid_stations_km=aids,
                sport=str(st.session_state.get("rp_sport") or "TRAIL_RUN"),
            )
            api.telemetry.track(
                "race_pacing.apply_aid_stations",
                "apply",
                module_id="race_pacing",
                metadata={"aid_count": len(aids)},
            )
            st.rerun()

    edited_segs = st.data_editor(segments_df, width="stretch", key="rp_seg_editor")
    total_km = float(pd.to_numeric(edited_segs.get("distanceKm", 0), errors="coerce").fillna(0).sum())
    total_asc = float(
        pd.to_numeric(edited_segs.get("ascentM", edited_segs.get("elevGainM", 0)), errors="coerce").fillna(0).sum()
    )
    total_sec = float(
        pd.to_numeric(edited_segs.get("timeSec", edited_segs.get("durationSec", 0)), errors="coerce").fillna(0).sum()
    )
    render_kpi_row(
        [
            ("Distance totale", fmt_km(total_km), None),
            ("D+ total", fmt_m(total_asc), None),
            ("Temps estimé", format_duration(int(total_sec)), None),
            ("Segments", str(len(edited_segs)), None),
        ]
    )

    if st.button("💾 Enregistrer la course", type="primary"):
        aid_km = st.session_state.get("rp_aid_km", [])
        saved_id = pacer_svc.save_race(
            race_name=race_name.strip() or "Course",
            aid_stations_km=aid_km,
            segments_df=edited_segs,
            race_id=st.session_state.get("rp_race_id"),
        )
        st.session_state["rp_race_id"] = saved_id
        st.session_state["rp_race_name"] = race_name.strip()
        st.session_state["rp_segments"] = edited_segs
        api.telemetry.track(
            "race_pacing.save_race",
            "save",
            module_id="race_pacing",
            metadata={"race_id": saved_id, "segments": len(edited_segs)},
        )
        st.success(f"Course enregistrée (`{saved_id}`).")
