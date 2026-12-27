"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import pandas as pd
import pydeck as pdk
import streamlit as st
from streamlit.logger import get_logger

from graph.elevation import prepare_elevation_plot_data, render_elevation_profile, render_grade_histogram
from graph.hr_cluster import create_activity_cluster_chart
from graph.hr_zones import (
    render_hr_zones_timeseries,
    render_zone_speed_table,
    render_zone_time_bars,
)
from graph.pacer_comparison import render_comparison_elevation_profile, render_delta_bar_chart
from graph.qq_lines import create_qq_line_chart
from graph.speed_profile import create_speed_profile_chart
from graph.timeseries import render_timeseries_charts
from persistence.csv_storage import CsvStorage
from persistence.repositories import ActivitiesRepo, PlannedSessionsRepo
from services.activity_detail_service import ActivityDetail, ActivityDetailService
from services.hr_zones_service import HrZonesService
from services.interval_comparison_service import IntervalComparisonService, LapSegment
from services.linking_service import LinkingService
from services.metrics_service import MetricsComputationService
from services.pacer_service import PacerService
from services.speed_profile_service import SpeedProfileService
from services.timeseries_service import TimeseriesService
from utils.config import load_config, redact
from utils.constants import BASE_MAP_STYLES, CHART_WIDTH_DEFAULT, MAPBOX_STYLES
from utils.elevation_preprocessing import preprocess_for_elevation_profile
from utils.formatting import (
    fmt_decimal,
    fmt_km,
    fmt_m,
    format_delta_minutes,
    format_duration,
    set_locale,
)
from utils.gpx_export import build_gpx_export
from utils.styling import apply_theme
from utils.ui_helpers import get_dialog_factory
from widgets.comparison_panel import render_comparison_panel
from widgets.comparison_table import render_comparison_table

logger = get_logger(__name__)

st.set_page_config(page_title="Running Manager - Activité", layout="wide")
apply_theme()

CHART_WIDTH = CHART_WIDTH_DEFAULT


def main() -> None:
    cfg = st.session_state.get("app_config")
    if cfg is None:
        cfg = load_config()
        st.session_state["app_config"] = cfg
    mapbox_token = st.session_state.get("mapbox_token")
    if mapbox_token is None:
        mapbox_token = cfg.mapbox_token
        if mapbox_token:
            st.session_state["mapbox_token"] = mapbox_token
    set_locale("fr_FR")
    storage = CsvStorage(cfg.data_dir)
    ts_service = TimeseriesService(cfg)
    speed_profile_service = SpeedProfileService(cfg)
    hr_zones_service = HrZonesService(storage, ts_service, speed_profile_service)
    detail_service = ActivityDetailService(storage, cfg, ts_service)
    pacer_service = PacerService(storage, cfg)
    activities_repo = ActivitiesRepo(storage)
    link_service = LinkingService(storage)
    metrics_service = MetricsComputationService(storage, config=cfg)
    planned_sessions_repo = PlannedSessionsRepo(storage)
    interval_comparison_service = IntervalComparisonService(storage, cfg)

    params = st.query_params

    def _first(value):
        if isinstance(value, list):
            return value[0] if value else None
        return value

    activity_id = _first(params.get("activityId")) or st.session_state.get("activity_view_id")
    athlete_id = _first(params.get("athleteId")) or st.session_state.get("activity_view_athlete")

    if activity_id:
        current_activity_id = _first(params.get("activityId"))
        current_athlete_id = _first(params.get("athleteId"))
        if str(current_activity_id or "") != str(activity_id):
            params["activityId"] = str(activity_id)
        if athlete_id and str(current_athlete_id or "") != str(athlete_id):
            params["athleteId"] = str(athlete_id)

    st.page_link("pages/Activities.py", label="← Retour au flux")

    if not activity_id:
        st.warning("Aucune activité sélectionnée.")
        st.stop()

    try:
        detail = detail_service.get_detail(athlete_id, str(activity_id))
    except Exception as exc:
        st.error(f"Impossible de charger l'activité : {exc}")
        st.stop()

    st.title(detail.title or "Activité")
    if detail.description:
        st.caption(detail.description)

    _render_summary(detail)
    _render_activity_actions(
        detail,
        activities_repo,
        link_service,
        metrics_service,
        ts_service,
    )
    render_comparison_panel(detail.comparison, detail.match_score)

    # Race pacing link section
    # Ensure activity_id is a string for consistency
    activity_id_str = str(activity_id)
    linked_race_id = _render_race_pacing_link(
        activity_id_str, athlete_id, activities_repo, pacer_service, ts_service, detail
    )
    _render_timeseries_section(ts_service, speed_profile_service, detail.activity_id)

    linked_planned_session = (
        planned_sessions_repo.get(detail.planned_session_id) if detail.planned_session_id else None
    )
    planned_session_type = str((linked_planned_session or {}).get("type") or "").strip().upper()
    show_interval_tab = planned_session_type == "INTERVAL_SIMPLE"

    tab_labels = ["🫀 Zones HR", "📈 Cluster / Profil / QQ", "🗺️ Élévation & Carte"]
    if show_interval_tab:
        tab_labels.append("🏁 Intervalles")
    if linked_race_id:
        tab_labels.append("🎯 Comparaison pacing vs réel")

    tabs = st.tabs(tab_labels)
    tab_index = 0
    with tabs[tab_index]:
        _render_hr_zones_section(hr_zones_service, detail.activity_id)
    tab_index += 1
    with tabs[tab_index]:
        _render_cluster_profile_qq_section(ts_service, speed_profile_service, detail.activity_id)
    tab_index += 1
    with tabs[tab_index]:
        _render_elevation_and_map_section(
            detail=detail,
            ts_service=ts_service,
            speed_profile_service=speed_profile_service,
            mapbox_token=mapbox_token,
        )
    tab_index += 1

    if show_interval_tab and linked_planned_session is not None:
        with tabs[tab_index]:
            _render_interval_comparison(
                interval_comparison_service,
                activity_id_str,
                linked_planned_session,
            )
        tab_index += 1

    if linked_race_id:
        with tabs[tab_index]:
            _render_pacing_comparison(activity_id_str, linked_race_id, pacer_service, ts_service)


def _render_activity_actions(
    detail: ActivityDetail,
    activities_repo: ActivitiesRepo,
    link_service: LinkingService,
    metrics_service: MetricsComputationService,
    ts_service: TimeseriesService,
) -> None:
    timeseries_df = ts_service.load(detail.activity_id)
    activity_route = pd.DataFrame()
    if (
        timeseries_df is not None
        and not timeseries_df.empty
        and {"lat", "lon"}.issubset(timeseries_df.columns)
    ):
        activity_route = timeseries_df.copy()
        activity_route["lat"] = pd.to_numeric(activity_route["lat"], errors="coerce")
        activity_route["lon"] = pd.to_numeric(activity_route["lon"], errors="coerce")
        valid_coordinates = (
            activity_route["lat"].between(-90, 90)
            & activity_route["lon"].between(-180, 180)
        )
        activity_route = activity_route.loc[valid_coordinates].reset_index(drop=True)
    has_route = len(activity_route) >= 2
    export_route = activity_route
    if len(export_route) < 2 and detail.map_path:
        export_route = pd.DataFrame(
            [{"lat": point.lat, "lon": point.lon} for point in detail.map_path]
        )
    gpx_data = build_gpx_export(export_route, name=detail.title or "Activity")
    filename_stem = "".join(
        character if character.isalnum() or character in "-_" else "-"
        for character in (detail.title or "activity").strip()
    ).strip("-_") or "activity"

    pace_column = (
        next(
            (
                column
                for column in ("paceKmh", "speed_km_h")
                if timeseries_df is not None and column in timeseries_df.columns
            ),
            None,
        )
    )
    has_historic_pace = False
    if has_route and pace_column is not None:
        pace_values = pd.to_numeric(activity_route[pace_column], errors="coerce")
        has_historic_pace = bool(pace_values.gt(0).any())
    has_elevation = (
        has_route
        and "elevationM" in activity_route.columns
        and bool(pd.to_numeric(activity_route["elevationM"], errors="coerce").notna().any())
    )
    can_replan = has_route and has_historic_pace and has_elevation

    col_recompute, col_link, col_export, col_replan = st.columns(4)
    with col_recompute:
        if st.button("Recalculer métriques", key=f"activity-recompute-{detail.activity_id}"):
            try:
                metrics_service.recompute_single_activity(detail.activity_id)
                st.success("Métriques recalculées.")
                st.rerun()
            except Exception as exc:
                logger.error("Failed to recompute metrics for activity %s: %s", detail.activity_id, exc)
                st.error(f"Impossible de recalculer les métriques : {exc}")
    with col_link:
        if detail.planned_session_id:
            st.caption("Séance déjà associée à cette activité.")
        elif st.button("Associer une séance", key=f"activity-link-{detail.activity_id}"):
            _open_activity_link_dialog(detail, activities_repo, link_service)
    with col_export:
        if gpx_data is not None:
            st.download_button(
                "Exporter GPX",
                data=gpx_data,
                file_name=f"{filename_stem}-{detail.activity_id}.gpx",
                mime="application/gpx+xml",
                key=f"activity-export-gpx-{detail.activity_id}",
                use_container_width=True,
            )
        else:
            st.button(
                "Exporter GPX",
                disabled=True,
                key=f"activity-export-gpx-disabled-{detail.activity_id}",
                use_container_width=True,
                help="Aucune trace GPS exploitable pour cette activité.",
            )
    with col_replan:
        if st.button(
            "Replanifier l'activité",
            disabled=not can_replan,
            key=f"activity-replan-{detail.activity_id}",
            use_container_width=True,
            help=(
                "Charge la trace et les allures enregistrées dans Race Pacing."
                if can_replan
                else "Cette action nécessite une trace GPS, des données d'altitude et d'allure."
            ),
        ):
            st.session_state["race_pacing_replan_request"] = {
                "activity_id": detail.activity_id,
                "activity_name": detail.title or f"Activité {detail.activity_id}",
                "timeseries_df": activity_route.copy(),
            }
            st.switch_page("pages/RacePacing.py")


def _open_activity_link_dialog(
    detail: ActivityDetail,
    activities_repo: ActivitiesRepo,
    link_service: LinkingService,
) -> None:
    factory = get_dialog_factory()
    if not factory:
        st.warning("Version de Streamlit sans prise en charge des dialogues.")
        return

    @factory("Associer une séance planifiée")
    def _dialog() -> None:
        activity_row = activities_repo.get(detail.activity_id)
        if not activity_row:
            st.error("Impossible de charger l'activité pour créer le lien.")
            return
        suggestions = link_service.suggest_for_activity(
            detail.athlete_id,
            pd.Series(activity_row),
            window_days=14,
        )
        if not suggestions:
            st.info("Aucune séance candidate dans la fenêtre ±14 jours.")
            return
        selected_idx = st.radio(
            "Séances correspondantes",
            list(range(len(suggestions))),
            format_func=lambda idx: _format_planned_suggestion_label(suggestions[idx]),
            index=0,
            key=f"activity-link-radio-{detail.activity_id}",
        )
        selected_id = str(suggestions[selected_idx]["plannedSessionId"])
        if st.button("Associer cette séance", type="primary", key=f"activity-link-confirm-{detail.activity_id}"):
            try:
                link_service.create_link(
                    athlete_id=detail.athlete_id,
                    activity_id=detail.activity_id,
                    planned_session_id=selected_id,
                    window_days=14,
                )
                st.success("Séance liée avec succès.")
                st.rerun()
            except Exception as exc:
                st.error(f"Impossible de créer le lien : {exc}")

    _dialog()


def _format_planned_suggestion_label(candidate: dict[str, object]) -> str:
    date_value = pd.to_datetime(candidate.get("date"), errors="coerce")
    if pd.notna(date_value):
        date_label = date_value.strftime("%d/%m/%Y")
    else:
        date_label = "-"
    type_label = str(candidate.get("type") or "-")
    distance = fmt_km(candidate.get("plannedDistanceKm")) if candidate.get("plannedDistanceKm") else "-"
    duration = format_duration(candidate.get("plannedDurationSec"), include_seconds=True)
    score_raw = pd.to_numeric(pd.Series([candidate.get("score")]), errors="coerce").iloc[0]
    if pd.notna(score_raw):
        score_label = f"{fmt_decimal(float(score_raw) * 100.0, 1)}%"
    else:
        score_label = "-"
    return f"{date_label} · {type_label} · {distance} · {duration} · {score_label}"


def _render_race_pacing_link(
    activity_id: str,
    athlete_id: str | None,
    activities_repo: ActivitiesRepo,
    pacer_service: PacerService,
    ts_service: TimeseriesService,
    detail: ActivityDetail,
) -> str | None:
    """Render race pacing link button with popup dialog.
    
    Returns:
        Linked race ID if linked, None otherwise
    """
    # Get linked race ID from race-pacing-link.csv
    # Ensure activity_id is a string
    activity_id_str = str(activity_id)
    linked_race_id = pacer_service.get_linked_race_id(activity_id_str)
    races_df = pacer_service.list_races()

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🔗 Lier un pacing", key=f"link_pacing_button_{activity_id}"):
            # Open dialog
            factory = get_dialog_factory()
            if not factory:
                st.warning("Version de Streamlit sans prise en charge des dialogues.")
                return linked_race_id

            @factory("Lier un pacing de course")
            def _dialog() -> None:
                if races_df.empty:
                    st.info("Aucun pacing de course disponible. Créez-en un dans la page 'Race Pacing'.")
                    return

                race_options = ["--- Aucun pacing ---"] + [
                    f"{row['name']} ({row['raceId']})" for _, row in races_df.iterrows()
                ]

                selected_idx = st.selectbox(
                    "Sélectionner un pacing",
                    range(len(race_options)),
                    format_func=lambda x: race_options[x],
                    index=0 if not linked_race_id else next(
                        (i for i, opt in enumerate(race_options) if linked_race_id in opt), 0
                    ),
                )

                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("✅ Lier", type="primary"):
                        if selected_idx > 0:
                            selected_race_id = race_options[selected_idx].split("(")[-1].rstrip(")")
                            try:
                                pacer_service.link_race_to_activity(activity_id_str, selected_race_id)
                                st.success("Pacing lié avec succès!")
                                st.rerun()
                            except Exception as e:
                                logger.error(f"Failed to link race: {e}", exc_info=True)
                                st.error(f"Erreur lors de la liaison: {str(e)}")
                        else:
                            # Unlink
                            pacer_service.unlink_race_from_activity(activity_id_str)
                            st.success("Pacing délié!")
                            st.rerun()

                with col_btn2:
                    if st.button("Annuler"):
                        pass  # Dialog will close

            _dialog()

    with col2:
        if linked_race_id:
            # Get race name
            loaded_race = pacer_service.load_race(linked_race_id)
            if loaded_race:
                race_name, _, _, _ = loaded_race
                st.success(f"✅ Pacing lié: **{race_name}**")
                if st.button("Délier", key=f"unlink_pacing_button_{activity_id_str}"):
                    pacer_service.unlink_race_from_activity(activity_id_str)
                    st.success("Pacing délié!")
                    st.rerun()
        else:
            st.info("Aucun pacing lié. Cliquez sur le bouton pour en lier un.")

    return linked_race_id


_SEGMENT_TYPE_LABELS = {
    "steep_up": "Montée raide",
    "run_up": "Montée",
    "flat": "Plat",
    "down": "Descente",
    "steep_down": "Descente raide",
}

_SEGMENT_TYPE_ORDER = ["steep_up", "run_up", "flat", "down", "steep_down"]


def _aggregate_pacing_deltas(df: pd.DataFrame) -> dict | None:
    """Aggregate pacing deltas for a group of segments (distance-weighted averages)."""
    n = len(df)
    if n == 0:
        return None

    time_valid = df.dropna(subset=["time_delta_sec"])
    time_delta_sec = float(time_valid["time_delta_sec"].sum()) if not time_valid.empty else None

    speed_valid = df.dropna(subset=["speed_delta_kmh"])
    if not speed_valid.empty and speed_valid["distance_km"].sum() > 0:
        total_dist = speed_valid["distance_km"].sum()
        avg_speed_delta = float(
            (speed_valid["speed_delta_kmh"] * speed_valid["distance_km"]).sum() / total_dist
        )
    else:
        avg_speed_delta = None

    speq_valid = df.dropna(subset=["speed_eq_delta_kmh"])
    if not speq_valid.empty and speq_valid["distance_km"].sum() > 0:
        total_dist = speq_valid["distance_km"].sum()
        avg_speed_eq_delta = float(
            (speq_valid["speed_eq_delta_kmh"] * speq_valid["distance_km"]).sum() / total_dist
        )
    else:
        avg_speed_eq_delta = None

    time_str = format_delta_minutes(time_delta_sec) if time_delta_sec is not None else "-"
    if avg_speed_delta is not None:
        sign = "+" if avg_speed_delta >= 0 else ""
        speed_str = f"{sign}{fmt_decimal(avg_speed_delta, 1)}"
    else:
        speed_str = "-"
    if avg_speed_eq_delta is not None:
        sign = "+" if avg_speed_eq_delta >= 0 else ""
        speed_eq_str = f"{sign}{fmt_decimal(avg_speed_eq_delta, 1)}"
    else:
        speed_eq_str = "-"

    return {
        "Segments": n,
        "Δ Temps": time_str,
        "Δ Vitesse (km/h)": speed_str,
        "Δ Vitesse-eq (km/h)": speed_eq_str,
    }


def _render_pacing_summary(
    comparison_df: pd.DataFrame,
    planned_segments_df: pd.DataFrame,
    pacer_service: PacerService,
) -> None:
    """Render general delta summary grouped by segment type."""
    if comparison_df.empty:
        return

    enriched_rows = []
    for _, row in comparison_df.iterrows():
        seg_id = int(row["segmentId"])
        seg_type = row.get("type", "unknown")
        distance_km = float(row["endKm"]) - float(row["startKm"])

        planned_seg_mask = planned_segments_df[planned_segments_df["segmentId"] == seg_id]
        planned_seg = planned_seg_mask.iloc[0] if not planned_seg_mask.empty else None
        elev_gain = float(planned_seg.get("elevGainM", 0) or 0) if planned_seg is not None else 0.0

        planned_time_sec = float(row.get("plannedTimeSec", 0) or 0)
        planned_speed_kmh = float(row.get("plannedSpeedKmh", 0) or 0)
        planned_speed_eq_kmh = float(row.get("plannedSpeedEqKmh", 0) or 0)

        if planned_speed_kmh == 0 and planned_time_sec > 0:
            planned_speed_kmh = (distance_km / planned_time_sec) * 3600
        if planned_speed_eq_kmh == 0 and planned_time_sec > 0:
            dist_eq = pacer_service.planner.compute_distance_eq_km(distance_km, elev_gain)
            if dist_eq > 0:
                planned_speed_eq_kmh = (dist_eq / planned_time_sec) * 3600

        actual_time_sec = row.get("actualTimeSec")
        actual_speed_kmh = row.get("actualSpeedKmh")
        actual_speed_eq_kmh = row.get("actualSpeedEqKmh")

        if actual_speed_kmh is None and actual_time_sec and actual_time_sec > 0:
            actual_speed_kmh = (distance_km / actual_time_sec) * 3600
        if actual_speed_eq_kmh is None and actual_time_sec and actual_time_sec > 0:
            dist_eq = pacer_service.planner.compute_distance_eq_km(distance_km, elev_gain)
            if dist_eq > 0:
                actual_speed_eq_kmh = (dist_eq / actual_time_sec) * 3600

        time_delta = (
            (actual_time_sec - planned_time_sec)
            if actual_time_sec is not None and planned_time_sec > 0
            else None
        )
        speed_delta = (
            (actual_speed_kmh - planned_speed_kmh)
            if actual_speed_kmh is not None and planned_speed_kmh > 0
            else None
        )
        speed_eq_delta = (
            (actual_speed_eq_kmh - planned_speed_eq_kmh)
            if actual_speed_eq_kmh is not None and planned_speed_eq_kmh > 0
            else None
        )

        enriched_rows.append({
            "type": seg_type,
            "distance_km": distance_km,
            "time_delta_sec": time_delta,
            "speed_delta_kmh": speed_delta,
            "speed_eq_delta_kmh": speed_eq_delta,
        })

    if not enriched_rows:
        return

    edf = pd.DataFrame(enriched_rows)

    # Global total metrics
    total_agg = _aggregate_pacing_deltas(edf)
    if total_agg:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Δ Temps total", total_agg["Δ Temps"])
        with col2:
            st.metric("Δ Vitesse moy.", total_agg["Δ Vitesse (km/h)"])
        with col3:
            st.metric("Δ Vitesse-eq moy.", total_agg["Δ Vitesse-eq (km/h)"])

    # Per-type breakdown table
    type_rows = []
    for seg_type in _SEGMENT_TYPE_ORDER:
        subset = edf[edf["type"] == seg_type]
        if subset.empty:
            continue
        agg = _aggregate_pacing_deltas(subset)
        if agg:
            agg["Type"] = _SEGMENT_TYPE_LABELS.get(seg_type, seg_type)
            type_rows.append(agg)

    if type_rows:
        display_cols = ["Type", "Segments", "Δ Temps", "Δ Vitesse (km/h)", "Δ Vitesse-eq (km/h)"]
        st.dataframe(
            pd.DataFrame(type_rows)[display_cols], use_container_width=True, hide_index=True
        )


def _render_pacing_comparison(
    activity_id: str,
    race_id: str,
    pacer_service: PacerService,
    ts_service: TimeseriesService,
) -> None:
    """Render pacing comparison tab with elevation profile, bar charts, and comparison table."""
    timeseries_df = ts_service.load(activity_id)
    if timeseries_df is None or timeseries_df.empty:
        st.warning(
            "Les données timeseries sont nécessaires pour comparer"
            " les segments planifiés avec les réels."
        )
        return

    # Get planned race data
    loaded_race = pacer_service.load_race(race_id)
    if not loaded_race:
        st.error("Impossible de charger le pacing de course.")
        return

    race_name, aid_stations_km, planned_segments_df, aid_stations_times = loaded_race

    # Preprocess timeseries for comparison
    metrics_df = pacer_service.preprocess_timeseries_for_pacing(timeseries_df)
    if metrics_df.empty:
        st.warning("Impossible de prétraiter les données timeseries.")
        return

    # Compare segments (cached on disk by race/activity pair).
    with st.spinner("Calcul de la comparaison pacing vs réel..."):
        comparison_df = pacer_service.compare_race_segments_with_activity(
            race_id,
            activity_id,
            timeseries_df,
        )
    if comparison_df is None or comparison_df.empty:
        st.warning(
            "Impossible de comparer les segments."
            " Vérifiez que les données timeseries sont disponibles."
        )
        return

    st.subheader(f"📊 Comparaison: {race_name}")

    # Summary deltas by segment type
    _render_pacing_summary(comparison_df, planned_segments_df, pacer_service)

    # Render elevation profile with comparison tooltips
    render_comparison_elevation_profile(
        metrics_df, planned_segments_df, comparison_df, aid_stations_km
    )

    # Render delta bar charts
    st.subheader("📈 Deltas par segment")
    render_delta_bar_chart(comparison_df, planned_segments_df, pacer_service)

    # Comparison table with computed missing values
    st.subheader("📋 Tableau de comparaison détaillé")
    render_comparison_table(comparison_df, planned_segments_df, pacer_service)


def _render_interval_comparison(
    interval_service: IntervalComparisonService,
    activity_id: str,
    planned_session: dict[str, object],
) -> None:
    st.subheader("Intervalles - Prévu vs Réalisé")
    try:
        rows = interval_service.compare(activity_id, planned_session)
    except Exception as exc:
        logger.exception("Failed to compute interval comparison: %s", exc)
        st.caption("Impossible de calculer la comparaison des intervalles.")
        return

    if not rows:
        st.caption("Aucune donnée de comparaison intervalle disponible.")
        return

    table_rows: list[dict[str, object]] = []
    for row in rows:
        planned = row.planned
        metrics = row.aggregated_metrics
        kind = planned.kind if planned is not None else "actual_only"

        planned_time = (
            format_duration(int(max(planned.sec, 0)), include_seconds=True) if planned is not None else "-"
        )
        actual_time = (
            format_duration(int(round(metrics.time_sec)), include_seconds=True)
            if metrics.time_sec > 0
            else "-"
        )

        table_rows.append(
            {
                "Segment": planned.section_label if planned is not None else "Hors plan",
                "Type": _interval_kind_label(kind),
                "Laps": _lap_span(row.laps),
                "Temps prévu": planned_time,
                "Temps réel": actual_time,
                "Vitesse": (
                    f"{fmt_decimal(metrics.avg_speed_kmh, 2)} km/h"
                    if metrics.avg_speed_kmh is not None
                    else "-"
                ),
                "VitesseEq": (
                    f"{fmt_decimal(metrics.speed_eq_kmh, 2)} km/h"
                    if metrics.speed_eq_kmh is not None
                    else "-"
                ),
                "Allure": _format_pace_min_km(metrics.pace_min_km),
                "FC moy": fmt_decimal(metrics.avg_hr, 0) if metrics.avg_hr is not None else "-",
                "D+": fmt_decimal(metrics.ascent_m, 1),
                "D-": fmt_decimal(metrics.descent_m, 1),
                "Distance (m)": (
                    fmt_decimal(metrics.distance_m, 1) if metrics.distance_m is not None else "-"
                ),
                "État": _interval_status_label(row.match_status),
                "__kind": kind,
                "__status": row.match_status,
            }
        )

    df = pd.DataFrame(table_rows)
    kinds = df["__kind"].tolist()
    statuses = df["__status"].tolist()
    display_df = df.drop(columns=["__kind", "__status"])

    def _style_interval_row(current_row: pd.Series) -> list[str]:
        idx = int(current_row.name)
        status = statuses[idx]
        kind = kinds[idx]
        if status == "actual_only":
            color = "background-color: #4c1d95; color: #e5e7eb"
        elif kind == "run":
            color = "background-color: #14532d; color: #e5e7eb"
        elif kind == "recovery":
            color = "background-color: #1e3a8a; color: #e5e7eb"
        else:
            color = ""
        return [color] * len(current_row)

    st.dataframe(
        display_df.style.apply(_style_interval_row, axis=1),
        use_container_width=True,
        hide_index=True,
    )


def _interval_kind_label(kind: str) -> str:
    if kind == "run":
        return "Run"
    if kind == "recovery":
        return "Recovery"
    return "Hors plan"


def _interval_status_label(status: str) -> str:
    if status == "matched":
        return "Matché"
    if status == "planned_only":
        return "Planifié non trouvé"
    return "Hors plan"


def _lap_span(laps: tuple[LapSegment, ...]) -> str:
    lap_ids = [lap.lap_index for lap in laps]
    if not lap_ids:
        return "-"
    if len(lap_ids) == 1:
        return f"L{lap_ids[0]}"
    contiguous = lap_ids == list(range(lap_ids[0], lap_ids[-1] + 1))
    if contiguous:
        return f"L{lap_ids[0]}-L{lap_ids[-1]}"
    return ", ".join(f"L{lap_id}" for lap_id in lap_ids)


def _format_pace_min_km(value: float | None) -> str:
    if value is None or value <= 0:
        return "-"
    minutes = int(value)
    seconds = int(round((value - minutes) * 60))
    if seconds >= 60:
        minutes += 1
        seconds -= 60
    return f"{minutes}:{seconds:02d}/km"


def _render_summary(detail: ActivityDetail) -> None:
    summary = detail.summary
    metrics = [
        ("Distance", fmt_km(summary.distance_km) if summary.distance_km is not None else "-"),
        ("Durée", format_duration(summary.moving_sec, include_seconds=True)),
        ("D+", fmt_m(summary.ascent_m) if summary.ascent_m is not None else "-"),
        ("FC moy", fmt_decimal(summary.avg_hr, 0) if summary.avg_hr is not None else "-"),
        ("TRIMP", fmt_decimal(summary.trimp, 1) if summary.trimp is not None else "-"),
        (
            "Dist. équiv.",
            fmt_decimal(summary.distance_eq_km, 1) if summary.distance_eq_km is not None else "-",
        ),
        ("HR shift", str(summary.hr_speed_shift) if summary.hr_speed_shift is not None else "-"),
    ]
    cols = st.columns(len(metrics))
    for (label, value), col in zip(metrics, cols):
        with col:
            st.metric(label, value)


def _render_timeseries_section(
    ts_service: TimeseriesService,
    speed_profile_service: SpeedProfileService,
    activity_id: str,
) -> None:
    st.subheader("Timeseries")
    charts = render_timeseries_charts(ts_service, activity_id, speed_profile_service)
    if charts:
        _render_timeseries_grid(charts)
    else:
        st.caption("Pas de données timeseries pour cette activité.")


def _render_timeseries_grid(charts: dict[str, object]) -> None:
    col1, col2 = st.columns(2)
    with col1:
        hr_chart = charts.get("hr")
        if hr_chart is not None:
            st.altair_chart(hr_chart, use_container_width=True)
    with col2:
        speed_chart = charts.get("speed")
        if speed_chart is not None:
            st.altair_chart(speed_chart, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        elevation_chart = charts.get("elevation")
        if elevation_chart is not None:
            st.altair_chart(elevation_chart, use_container_width=True)
    with col4:
        speed_eq_chart = charts.get("speed_eq")
        if speed_eq_chart is not None:
            st.altair_chart(speed_eq_chart, use_container_width=True)
        elif "speed" in charts:
            st.caption("SpeedEq indisponible (données GPS insuffisantes).")


def _render_activity_cluster_section(ts_service: TimeseriesService, activity_id: str) -> None:
    st.subheader("Clusters FC / Vitesse")
    metrics_ts_df = ts_service.load_metrics_ts(activity_id)
    if metrics_ts_df is None or metrics_ts_df.empty:
        st.caption("Données de cluster indisponibles.")
        return
    speed_mode = st.radio(
        "Métrique vitesse",
        ["Vitesse", "Vitesse équivalente"],
        horizontal=True,
        key=f"activity-cluster-speed-mode-{activity_id}",
    )
    speed_type = "speedeq" if speed_mode == "Vitesse équivalente" else "speed"
    chart = create_activity_cluster_chart(metrics_ts_df, speed_type=speed_type, chart_width=CHART_WIDTH)
    if chart is None:
        st.caption("Données de cluster indisponibles.")
        return
    st.altair_chart(chart, use_container_width=True)


def _render_cluster_profile_qq_section(
    ts_service: TimeseriesService,
    speed_profile_service: SpeedProfileService,
    activity_id: str,
) -> None:
    st.subheader("Clusters FC / Vitesse")
    metrics_ts_df = _load_or_compute_metrics_ts(ts_service, speed_profile_service, activity_id)
    if metrics_ts_df is None or metrics_ts_df.empty:
        st.caption("Données de cluster indisponibles.")
    else:
        speed_mode = st.radio(
            "Métrique vitesse",
            ["Vitesse", "Vitesse équivalente"],
            horizontal=True,
            key=f"activity-cluster-speed-mode-{activity_id}",
        )
        speed_type = "speedeq" if speed_mode == "Vitesse équivalente" else "speed"
        chart = create_activity_cluster_chart(metrics_ts_df, speed_type=speed_type, chart_width=CHART_WIDTH)
        if chart is None:
            st.caption("Données de cluster indisponibles.")
        else:
            st.altair_chart(chart, use_container_width=True)

    _render_speed_profile_section(speed_profile_service, activity_id)

    st.subheader("QQ-lines")
    _render_qq_lines_section(metrics_ts_df)


def _load_or_compute_metrics_ts(
    ts_service: TimeseriesService,
    speed_profile_service: SpeedProfileService,
    activity_id: str,
) -> pd.DataFrame | None:
    metrics_ts_df = ts_service.load_metrics_ts(activity_id)
    if metrics_ts_df is not None and not metrics_ts_df.empty:
        return metrics_ts_df
    try:
        speed_profile_service.compute_all_metrics_ts(activity_id)
    except Exception as exc:
        logger.debug("Unable to compute metrics_ts for %s: %s", activity_id, exc)
    metrics_ts_df = ts_service.load_metrics_ts(activity_id)
    if metrics_ts_df is None or metrics_ts_df.empty:
        return None
    return metrics_ts_df


def _render_qq_lines_section(metrics_ts_df: pd.DataFrame | None) -> None:
    if metrics_ts_df is None or metrics_ts_df.empty:
        st.caption("Données QQ indisponibles.")
        return

    hr_series = (
        metrics_ts_df["hr_shifted"]
        if "hr_shifted" in metrics_ts_df.columns
        else metrics_ts_df["hr_smooth"]
        if "hr_smooth" in metrics_ts_df.columns
        else pd.Series(dtype=float)
    )
    speed_series = (
        metrics_ts_df["speed_smooth"]
        if "speed_smooth" in metrics_ts_df.columns
        else pd.Series(dtype=float)
    )
    speed_eq_series = (
        metrics_ts_df["speedeq_smooth"]
        if "speedeq_smooth" in metrics_ts_df.columns
        else pd.Series(dtype=float)
    )

    hr_chart = create_qq_line_chart(hr_series, title="HR", chart_width=300, chart_height=230)
    speed_chart = create_qq_line_chart(speed_series, title="Vitesse", chart_width=300, chart_height=230)
    speed_eq_chart = create_qq_line_chart(
        speed_eq_series,
        title="Vitesse équivalente",
        chart_width=300,
        chart_height=230,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        if hr_chart is not None:
            st.altair_chart(hr_chart, use_container_width=True)
        else:
            st.caption("QQ-line HR indisponible.")
    with col2:
        if speed_chart is not None:
            st.altair_chart(speed_chart, use_container_width=True)
        else:
            st.caption("QQ-line vitesse indisponible.")
    with col3:
        if speed_eq_chart is not None:
            st.altair_chart(speed_eq_chart, use_container_width=True)
        else:
            st.caption("QQ-line vitesse équivalente indisponible.")


def _render_speed_profile_section(
    speed_profile_service: SpeedProfileService,
    activity_id: str,
) -> None:
    st.subheader("Profils de vitesse maximale")
    profile_df = speed_profile_service.load_speed_profile(activity_id)
    if profile_df is None:
        try:
            speed_profile_service.compute_and_store_speed_profile(activity_id)
            profile_df = speed_profile_service.load_speed_profile(activity_id)
        except Exception as exc:
            logger.exception("Failed to compute speed profile: %s", exc)
            profile_df = None

    if profile_df is not None and not profile_df.empty:
        chart = create_speed_profile_chart(profile_df, chart_width=CHART_WIDTH)
        st.altair_chart(chart, use_container_width=True)
    else:
        st.caption("Impossible de charger ou calculer le profil de vitesse pour cette activité.")


def _render_hr_zones_section(hr_zones_service: HrZonesService, activity_id: str) -> None:
    st.subheader("Zones HR (GMM)")
    try:
        computed = hr_zones_service.get_or_compute_zones(activity_id)
    except Exception as exc:
        logger.exception("Failed to load HR zones: %s", exc)
        computed = None

    if computed is None:
        st.caption("Pas de données HR exploitables pour cette activité.")
        return

    zones_ts_df, summary_df = computed
    col1, col2 = st.columns(2)
    with col1:
        timeseries_chart = render_hr_zones_timeseries(zones_ts_df)
        if timeseries_chart is not None:
            st.altair_chart(timeseries_chart, use_container_width=True)
        else:
            st.caption("Visualisation HR par zone indisponible.")
    with col2:
        time_chart = render_zone_time_bars(summary_df)
        if time_chart is not None:
            st.altair_chart(time_chart, use_container_width=True)
        else:
            st.caption("Répartition du temps par zone indisponible.")

    speed_table = render_zone_speed_table(summary_df)
    if speed_table.empty:
        st.caption("Aucune statistique de vitesse disponible par zone.")
    else:
        st.dataframe(speed_table, use_container_width=True)


def _render_elevation_and_map_section(
    detail: ActivityDetail,
    ts_service: TimeseriesService,
    speed_profile_service: SpeedProfileService,
    mapbox_token: str | None,
) -> None:
    st.subheader("Profil d'élévation")
    df = ts_service.load(detail.activity_id)
    if df is not None and not df.empty and "lat" in df.columns and "lon" in df.columns:
        _render_elevation_profile(df, speed_profile_service, detail.activity_id)
    else:
        st.caption("Données insuffisantes pour le profil d'élévation.")

    st.subheader("Trace sur la carte")
    map_choice = _select_map_style(mapbox_token)
    _render_map(detail, map_choice, mapbox_token)


def _select_map_style(mapbox_token: str | None) -> dict:
    styles = list(BASE_MAP_STYLES)
    if mapbox_token:
        styles.extend(MAPBOX_STYLES)
    labels = [style["label"] for style in styles]
    default_label = st.session_state.get("activity_map_style_label", labels[0])
    if default_label not in labels:
        default_label = labels[0]
    selection = st.selectbox(
        "Fond de carte",
        labels,
        index=labels.index(default_label),
        help=(
            "Ajoutez MAPBOX_TOKEN dans `.env` pour débloquer les fonds Mapbox supplémentaires."
            if not mapbox_token
            else ""
        ),
    )
    st.session_state["activity_map_style_label"] = selection
    return next(style for style in styles if style["label"] == selection)




def _render_elevation_profile(
    df: pd.DataFrame,
    speed_profile_service: SpeedProfileService | None = None,
    activity_id: str | None = None,
) -> None:
    """Render elevation profile with grade-based color coding and histogram."""
    # Preprocess timeseries to compute grade metrics (uses cache if available)
    metrics_df = preprocess_for_elevation_profile(df, speed_profile_service, activity_id)

    if metrics_df is None or metrics_df.empty:
        st.caption("Données insuffisantes pour le profil d'élévation détaillé.")
        return

    # Prepare data for plotting
    plot_df = prepare_elevation_plot_data(metrics_df)
    if plot_df is None or plot_df.empty:
        st.caption("Données insuffisantes pour le profil d'élévation détaillé.")
        return

    # Render the elevation profile visualization
    try:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("**Profil d'élévation avec pente (Interactif)**")
            render_elevation_profile(plot_df)
        with col2:
            st.markdown("**Distribution des pentes**")
            render_grade_histogram(metrics_df)
    except Exception as e:
        logger.warning(f"Failed to render elevation profile: {e}", exc_info=True)
        st.caption("Erreur lors du rendu du profil d'élévation.")


def _build_map_deck(
    detail: ActivityDetail, map_choice: dict, mapbox_token: str | None
) -> pdk.Deck | None:
    logger.info(
        "Building map deck for activity %s with map choice %s and mapbox token %s",
        detail.activity_id,
        map_choice,
        mapbox_token,
    )
    if not detail.map_path:
        logger.debug("Skipping map render: no path for activity %s", detail.activity_id)
        return None

    path_coords = [[point.lon, point.lat] for point in detail.map_path]
    if not path_coords:
        logger.debug("Skipping map render: empty path for activity %s", detail.activity_id)
        return None

    data = [{"path": path_coords}]
    initial = pdk.ViewState(
        latitude=detail.map_path[0].lat,
        longitude=detail.map_path[0].lon,
        zoom=13,
        pitch=0,
    )
    layer = pdk.Layer(
        "PathLayer",
        data=data,
        get_path="path",
        get_color=[255, 99, 71],
        width_scale=20,
        width_min_pixels=3,
    )
    provider = map_choice.get("provider", "carto")
    style = map_choice.get("style", "light")
    import os

    logger.debug("MAPBOX_API_KEY: %s", os.getenv("MAPBOX_API_KEY"))
    logger.debug(
        "Building map deck for activity %s with provider=%s style=%s points=%d",
        detail.activity_id,
        provider,
        style,
        len(path_coords),
    )
    deck_kwargs: dict = {
        "layers": [layer],
        "initial_view_state": initial,
        "map_provider": provider,
        "map_style": style,
        "tooltip": False,
    }
    if provider == "mapbox":
        if not mapbox_token:
            logger.warning(
                "Mapbox style requested without token for activity %s (style=%s)",
                detail.activity_id,
                style,
            )
            return None
        redacted_token = redact(mapbox_token)
        logger.debug(
            "Applying Mapbox token for activity %s (style=%s, token=%s)",
            detail.activity_id,
            style,
            redacted_token,
        )
        # current_token = getattr(pdk.settings, "mapbox_api_key", None)
        # if current_token != mapbox_token:
        #     pdk.settings.mapbox_api_key = mapbox_token
        #     logger.info(
        #         "Updated pydeck Mapbox token for activity %s (token=%s)",
        #         detail.activity_id,
        #         redacted_token,
        #     )
        # deck_kwargs["api_keys"] = {"mapbox": mapbox_token}
    deck = pdk.Deck(**deck_kwargs)
    # if provider == "mapbox" and mapbox_token:
    #     deck.mapbox_key = mapbox_token
    #     logger.debug(
    #         "Set deck.mapbox_key manually for activity %s (token=%s)",
    #         detail.activity_id,
    #         redact(mapbox_token),
    #     )
    return deck


def _render_map(detail: ActivityDetail, map_choice: dict, mapbox_token: str | None) -> None:
    provider = map_choice.get("provider")
    if provider == "mapbox":
        redacted = redact(mapbox_token)
        st.caption(
            f"Fond de carte Mapbox : {map_choice.get('label')} (jeton {redacted or 'absent'})"
        )
    else:
        st.caption(f"Fond de carte Carto : {map_choice.get('label')}")
    deck = _build_map_deck(detail, map_choice, mapbox_token)
    if deck is None:
        logger.debug(
            "No deck generated for activity %s with provider %s",
            detail.activity_id,
            map_choice.get("provider"),
        )
        st.caption(detail.map_notice or "Aucune donnée de trace disponible.")
        return
    deck_token = getattr(deck, "mapbox_key", None)
    logger.debug(
        "Deck mapbox key attribute for activity %s: %s",
        detail.activity_id,
        redact(deck_token),
    )
    st.pydeck_chart(deck)


if __name__ == "__main__":
    main()
