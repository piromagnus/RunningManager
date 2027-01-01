"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Slot renderers and EventBus hooks for the pluggable Climbs & Descents module.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.events import ActivitiesImported, DomainEvent, MetricsRecomputed
from core.sports import normalize_sport_type
from core.ui.components import render_kpi_row
from core.ui.echarts import render_echarts
from modules.climbs.charts import build_segmented_elevation_option
from modules.climbs.power import Bike, calculate
from modules.climbs.segmentation import CLIMB_SPORTS, format_anomaly_reasons, vma_group_label
from modules.climbs.service import ClimbsService
from utils.formatting import fmt_decimal, format_duration

LOGGER = logging.getLogger(__name__)


def format_ranking_table(ranking: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    """Build French-display ranking DataFrame with grade and explicit anomaly reasons."""
    display_cols = [
        "rank", "name", "startTime", "segmentId", "distanceKm", "elevGainM", "elevLossM",
        "avgGrade", "movingSec", metric_col, "meanHrr", "anomalyReasons", "isExcluded",
    ]
    if "bikeWkg" in ranking:
        display_cols.extend(["elapsedSec", "bikeWkg", "bikeW"])
    display_cols = [c for c in dict.fromkeys(display_cols) if c in ranking.columns]
    df = ranking[display_cols].copy()
    for col, digits in (("bikeWkg", 2), ("bikeW", 0)):
        if col in df:
            df[col] = df[col].map(lambda v, digits=digits: fmt_decimal(v, digits) if pd.notna(v) else "—")
    if "anomalyReasons" in df.columns:
        df["anomalyReasons"] = df["anomalyReasons"].map(
            lambda r: f"⚠️ {format_anomaly_reasons(r)}" if format_anomaly_reasons(r) else ""
        )
    if "avgGrade" in df.columns:
        df["avgGrade"] = (pd.to_numeric(df["avgGrade"], errors="coerce") * 100.0).round(1)
    rename_map = {
        "elapsedSec": "Écoulé (s)", "bikeWkg": "W/kg", "bikeW": "W estimés",
        "rank": "#", "name": "Activité", "startTime": "Date", "segmentId": "Seg",
        "distanceKm": "Dist (km)", "elevGainM": "D+ (m)", "elevLossM": "D- (m)",
        "avgGrade": "Pente %", "movingSec": "Temps (s)", "meanHrr": "%HRR",
        "isExcluded": "Exclu", "anomalyReasons": "Alerte", "vamMovMh": "m+/h",
        "descentMovMh": "m-/h", "vceMhPerPctHrr": "m+/h/%HRR",
    }
    df = df.rename(columns=rename_map)
    if "Date" in df.columns:
        df["Date"] = df["Date"].astype(str).str.slice(0, 10)
    if "Temps (s)" in df.columns:
        df["Temps (s)"] = (pd.to_numeric(df["Temps (s)"], errors="coerce") / 60.0).round(1)
        df = df.rename(columns={"Temps (s)": "Mobile (min)"})
    if "%HRR" in df.columns:
        df["%HRR"] = (pd.to_numeric(df["%HRR"], errors="coerce") * 100.0).round(0)
    return df


def _segment_table_df(segments: pd.DataFrame) -> pd.DataFrame:
    """Build a clean French-display DataFrame from raw segment rows."""
    if segments.empty:
        return pd.DataFrame()
    rows: list[Dict[str, Any]] = []
    for _, s in segments.iterrows():
        is_climb = s.get("segmentType") == "climb"
        rows.append(
            {
                "#": int(s.get("segmentId", 0)),
                "Type": "Montée" if is_climb else "Descente",
                "km": f"{s.get('startKm', 0):.1f}–{s.get('endKm', 0):.1f}",
                "Dist (km)": round(float(s.get("distanceKm", 0.0)), 2),
                "D+ (m)": round(float(s.get("elevGainM", 0.0)), 0),
                "D- (m)": round(float(s.get("elevLossM", 0.0)), 0),
                "Durée": format_duration(float(s.get("elapsedSec", 0.0))),
                "Dénivelé/h": round(
                    float(s.get("vamMovMh", 0.0) if is_climb else s.get("descentMovMh", 0.0)), 0
                ),
                "Pente %": round(float(s.get("avgGrade", 0.0)) * 100.0, 1),
                "FC moy": round(float(s.get("meanHr", 0.0)), 0) if pd.notna(s.get("meanHr")) else "—",
                "%HRR": round(float(s.get("meanHrr", 0.0)) * 100.0, 0) if pd.notna(s.get("meanHrr")) else "—",
                "Alerte": (
                    f"⚠️ {format_anomaly_reasons(s.get('anomalyReasons'))}"
                    if bool(s.get("isAnomaly", False))
                    else ""
                ),
            }
        )
    return pd.DataFrame(rows)


def render_activity_climbs_tab(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.tabs`: segmented elevation, KPIs, segment table, exclusions."""
    activity_id = str(ctx.get("activity_id") or "")
    if not activity_id:
        return

    # Resolve sport from activities table
    sport = ""
    athlete_id = None
    try:
        acts = api.store.read_csv("activities.csv")
        if not acts.empty and "activityId" in acts.columns:
            match = acts[acts["activityId"].astype(str) == activity_id]
            if not match.empty:
                row = match.iloc[0]
                sport = normalize_sport_type(row.get("sportType"))
                athlete_id = str(row.get("athleteId") or "") or None
    except Exception:
        pass

    ts_df = ctx.get("timeseries_df")
    if not isinstance(ts_df, pd.DataFrame):
        ts_df = pd.DataFrame()

    # Check if sport is eligible or has significant elevation change
    has_elevation = False
    if not ts_df.empty and "elevationM" in ts_df.columns:
        elev = pd.to_numeric(ts_df["elevationM"], errors="coerce").dropna()
        if len(elev) > 1:
            has_elevation = bool(elev.max() - elev.min() >= 30.0)

    if sport not in CLIMB_SPORTS and not has_elevation:
        st.info("Cette activité n'est pas un sport de montée (ski de rando, trail, rando, vélo) "
                "et ne présente pas de dénivelé significatif.")
        return

    svc = ClimbsService(api)
    segments = svc.get_or_compute_activity_climbs(activity_id, athlete_id=athlete_id)

    if segments.empty:
        st.info("Aucun segment de montée/descente détecté pour cette activité.")
        return

    # KPIs
    climbs = segments[segments["segmentType"] == "climb"]
    descents = segments[segments["segmentType"] == "descent"]
    best_vam = float(climbs["vamMovMh"].max()) if not climbs.empty else 0.0
    best_desc = float(descents["descentMovMh"].max()) if not descents.empty else 0.0

    vma_summary = None
    if athlete_id and sport in CLIMB_SPORTS:
        vma_summary = svc.get_vma_group_summary(athlete_id, sport)

    kpi_items: list[tuple[str, str, Any]] = [
        ("Montées", str(len(climbs)), None),
        ("Descentes", str(len(descents)), None),
        ("Meilleur m+/h", fmt_decimal(best_vam, 0) if best_vam > 0 else "—", None),
        ("Meilleur m-/h", fmt_decimal(best_desc, 0) if best_desc > 0 else "—", None),
    ]
    if vma_summary and pd.notna(vma_summary.get("vma_mh")):
        vma_mh = vma_summary["vma_mh"]
        vma_kmh = vma_summary.get("vma_kmh_eq")
        conf = vma_summary.get("confidence", "?")
        glabel = vma_summary.get("vma_group_label") or vma_group_label(sport)
        sub = f"{fmt_decimal(vma_kmh, 1)} km/h-eq · confiance {conf}" if pd.notna(vma_kmh) else f"confiance {conf}"
        kpi_items.append((f"VMA montée ({glabel})", f"{fmt_decimal(vma_mh, 0)} m+/h", sub))
    render_kpi_row(kpi_items)

    # Segmented elevation chart
    if not ts_df.empty:
        render_echarts(
            build_segmented_elevation_option(ts_df, segments),
            height=300,
            key=f"climbs_elev_{activity_id}",
        )

    # Segment table
    st.markdown("**Segments détectés**")
    table_df = _segment_table_df(segments)
    if sport == "RIDE":
        mass = svc.athlete_mass(athlete_id) if athlete_id else None
        bike = st.session_state.get(f"bike_model_{athlete_id}", Bike(mass or 70.0))
        trace = (
            ts_df if not ts_df.empty else api.store.read_activity_dataset("timeseries", activity_id)
        )
        rides = segments.assign(sportType=row.get("sportType"))
        calculated, _ = calculate(rides, lambda _: trace, bike)
        if calculated.bikeW.notna().any():
            table_df["W/kg"] = calculated.bikeWkg.map(
                lambda x: fmt_decimal(x, 2) if pd.notna(x) else "—"
            )
            table_df["W estimés"] = calculated.bikeW.map(
                lambda x: fmt_decimal(x, 0) if pd.notna(x) else "—"
            )
            st.caption(
                f"Estimation au pédalier · hypothèse cycliste {fmt_decimal(bike.rider, 1)} kg, "
                f"matériel {fmt_decimal(bike.equipment, 1)} kg. Réglages dans Montées."
            )
    if not table_df.empty:
        st.dataframe(table_df, width="stretch", hide_index=True)

    # Exclusion management
    excluded = svc.excluded_keys(athlete_id) if athlete_id else set()
    with st.expander("🚫 Exclure / Restaurer un segment du classement", expanded=False):
        seg_options = {
            f"Segment #{int(s['segmentId'])} — {'Montée' if s['segmentType'] == 'climb' else 'Descente'} "
            f"({s['startKm']:.1f}–{s['endKm']:.1f} km, D+ {s['elevGainM']:.0f} m)": int(s["segmentId"])
            for _, s in segments.iterrows()
        }
        if seg_options:
            chosen_label = st.selectbox(
                "Segment",
                list(seg_options.keys()),
                key=f"climbs_excl_seg_{activity_id}",
            )
            seg_id = seg_options[chosen_label]
            is_currently_excluded = (activity_id, seg_id) in excluded
            reason = st.text_input(
                "Raison (optionnel)",
                value="",
                key=f"climbs_excl_reason_{activity_id}",
            )
            btn_label = "✅ Restaurer au classement" if is_currently_excluded else "🚫 Exclure du classement"
            if st.button(btn_label, key=f"climbs_excl_btn_{activity_id}", width="stretch"):
                if not athlete_id:
                    st.warning("Athlète non résolu — exclusion impossible.")
                else:
                    if is_currently_excluded:
                        svc.restore_segment(athlete_id, activity_id, seg_id)
                        action = "restore"
                    else:
                        svc.exclude_segment(athlete_id, activity_id, seg_id, reason=reason or "manual")
                        action = "exclude"
                    api.telemetry.track(
                        "climbs.exclude_toggle",
                        action,
                        module_id="climbs",
                        athlete_id=athlete_id,
                        metadata={"activity_id": activity_id, "segment_id": seg_id},
                    )
                    st.toast("Segment restauré." if action == "restore" else "Segment exclu du classement.")
                    st.rerun()


def on_activities_imported(api: Any, event: DomainEvent) -> None:
    """EventBus hook: incrementally compute climbs for newly imported activities."""
    if not isinstance(event, ActivitiesImported) or not event.activity_ids:
        return
    try:
        svc = ClimbsService(api)
        acts = api.store.read_csv("activities.csv")
        if acts.empty:
            return
        for aid in event.activity_ids:
            aid_str = str(aid)
            match = acts[acts["activityId"].astype(str) == aid_str]
            if match.empty:
                continue
            sport = normalize_sport_type(match.iloc[0].get("sportType"))
            if sport not in CLIMB_SPORTS:
                continue
            athlete_id = str(match.iloc[0].get("athleteId") or "") or None
            svc.get_or_compute_activity_climbs(aid_str, athlete_id=athlete_id)
    except Exception:
        LOGGER.warning("on_activities_imported: climbs computation failed", exc_info=True)


def on_metrics_recomputed(api: Any, event: DomainEvent) -> None:
    """EventBus hook: recompute climbs for activities whose metrics were refreshed."""
    if not isinstance(event, MetricsRecomputed) or not event.activity_ids:
        return
    try:
        svc = ClimbsService(api)
        acts = api.store.read_csv("activities.csv")
        if acts.empty:
            return
        for aid in event.activity_ids:
            aid_str = str(aid)
            match = acts[acts["activityId"].astype(str) == aid_str]
            if match.empty:
                continue
            sport = normalize_sport_type(match.iloc[0].get("sportType"))
            if sport not in CLIMB_SPORTS:
                continue
            athlete_id = str(match.iloc[0].get("athleteId") or "") or event.athlete_id
            svc.get_or_compute_activity_climbs(aid_str, athlete_id=athlete_id, force=True)
    except Exception:
        LOGGER.warning("on_metrics_recomputed: climbs recomputation failed", exc_info=True)
