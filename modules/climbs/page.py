"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Climbs & Ranking page (<= 240 lines): per-sport climb/descent ranking,
VMA montée estimation, D+ bucket filters, and persistent segment exclusions.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.sports import sport_label
from core.ui.components import render_kpi_row, select_athlete
from core.ui.echarts import render_echarts
from modules.climbs.charts import build_vam_ranking_option, build_vma_envelope_option
from modules.climbs.power_ui import bike_ranking, render_power, settings
from modules.climbs.segmentation import (
    CLIMB_SPORTS,
    VMA_GROUPS,
    format_anomaly_reasons,
    vma_group_for_sport,
    vma_group_label,
    vma_group_sports,
)
from modules.climbs.service import ClimbsService
from modules.climbs.slots import format_ranking_table
from utils.formatting import fmt_decimal

_SPORT_OPTIONS = list(CLIMB_SPORTS)
_SEGMENT_TYPES = {"Montées (m+/h)": "climb", "Descentes (m-/h)": "descent"}
_D_PLUS_BUCKETS = {
    "Tous": (0.0, None),
    "< 300 m": (0.0, 300.0),
    "300 – 700 m": (300.0, 700.0),
    "> 700 m": (700.0, None),
}


def _sort_metrics_for(sport: str, segment_type: str) -> dict[str, str]:
    """Return available sort metrics for the sport & segment type."""
    metrics = {"VAM mobile (m+/h)" if segment_type == "climb" else "VAM descente (m-/h)":
               "vamMovMh" if segment_type == "climb" else "descentMovMh"}
    if segment_type == "climb":
        metrics["Efficacité cardiaque (m+/h/%HRR)"] = "vceMhPerPctHrr"
    metrics["D+ / D- (m)"] = "elevGainM" if segment_type == "climb" else "elevLossM"
    if sport == "RIDE" and segment_type == "climb":
        metrics["Puissance (W/kg)"] = "bikeWkg"
        metrics["Puissance (W)"] = "bikeW"
    return metrics


def _metric_col_for(segment_type: str, sort_label: str, sort_map: dict[str, str]) -> str:
    return sort_map.get(sort_label, "vamMovMh" if segment_type == "climb" else "descentMovMh")


def _y_name_for(metric_col: str, segment_type: str) -> str:
    if metric_col in ("vamMovMh", "descentMovMh"):
        return "m+/h" if segment_type == "climb" else "m-/h"
    if metric_col == "vceMhPerPctHrr":
        return "m+/h par %HRR"
    if metric_col == "bikeW":
        return "W"
    if metric_col == "bikeWkg":
        return "W/kg"
    return "D+ (m)" if segment_type == "climb" else "D- (m)"


def render_climbs_page(api: Any) -> None:
    """Render the dedicated Climbs & Ranking page."""
    st.title("🧗 Montées & Descentes")
    athlete_id = select_athlete(api, key="climbs_athlete_id")
    if not athlete_id:
        return

    svc = ClimbsService(api)

    # --- Controls ---
    c1, c2, c3, c4 = st.columns(4)
    sport = c1.selectbox("Sport", _SPORT_OPTIONS, format_func=sport_label, key="climbs_sport")
    seg_label = c2.selectbox("Type de segment", list(_SEGMENT_TYPES.keys()), key="climbs_seg_type")
    segment_type = _SEGMENT_TYPES[seg_label]
    bucket_label = c3.selectbox("Dénivelé", list(_D_PLUS_BUCKETS.keys()), key="climbs_bucket")
    min_gain, max_gain = _D_PLUS_BUCKETS[bucket_label]
    sort_map = _sort_metrics_for(sport, segment_type)
    sort_label = c4.selectbox("Trier par", list(sort_map.keys()), key="climbs_sort")
    metric_col = _metric_col_for(segment_type, sort_label, sort_map)

    c5, c6, c7 = st.columns([2, 2, 3])
    include_anomalies = c5.checkbox(
        "Inclure alertes auto (vérif. manuelle)", value=True, key="climbs_inc_anom"
    )
    include_excluded = c6.checkbox("Inclure exclus manuels", value=False, key="climbs_inc_excl")
    if c7.button("🔄 Recalculer les segments", key="climbs_recompute", width="stretch"):
        recompute_sports = vma_group_sports(sport)
        with api.telemetry.measure(
            "climbs.recompute",
            "recompute",
            module_id="climbs",
            athlete_id=athlete_id,
            metadata={"sport": sport, "sports": list(recompute_sports)},
        ):
            with st.spinner("Recalcul des segments en cours…"):
                svc.ensure_athlete_climbs(athlete_id, sports=recompute_sports, force=True)
        st.success("Segments recalculés.")
        st.rerun()

    # --- VMA montée par discipline (Trail+Rando, Cyclisme, Ski de rando) ---
    vma_by_group: dict[str, dict[str, Any]] = {}
    if segment_type == "climb":
        vma_by_group = svc.get_all_vma_summaries(athlete_id, include_anomalies=include_anomalies)
        vma_cards: list[tuple[str, str, Any]] = []
        for gkey in VMA_GROUPS:
            gs = vma_by_group.get(gkey, {})
            glabel = vma_group_label(gkey)
            val = gs.get("vma_mh")
            if val is not None and pd.notna(val):
                kmh = gs.get("vma_kmh_eq")
                conf = gs.get("confidence", "?")
                n_s = int(gs.get("sample_count", 0))
                sub = f"{fmt_decimal(kmh, 1)} km/h-eq · {conf} · {n_s} montées" if pd.notna(kmh) else f"{conf} · {n_s}"
                vma_cards.append((f"VMA montée — {glabel}", f"{fmt_decimal(val, 0)} m+/h", sub))
            else:
                vma_cards.append((f"VMA montée — {glabel}", "—", "Données insuffisantes"))
        render_kpi_row(vma_cards)

    # --- Ranking data ---
    ranking = svc.get_ranking(
        athlete_id,
        sport=sport,
        segment_type=segment_type,
        min_gain_m=min_gain,
        max_gain_m=max_gain,
        sort_by=metric_col,
        include_excluded=include_excluded,
        include_anomalies=include_anomalies,
    )

    bike = None
    if sport == "RIDE" and segment_type == "climb" and not ranking.empty:
        bike = settings(athlete_id, svc.athlete_mass(athlete_id))
        ranking, records = bike_ranking(api.store, ranking, bike, metric_col)

    # --- Ranking KPI row ---
    kpi_items: list[tuple[str, str, Any]] = []
    if not ranking.empty:
        best_val = pd.to_numeric(ranking[metric_col], errors="coerce").max()
        best_label = "Meilleur m+/h" if segment_type == "climb" else "Meilleur m-/h"
        if metric_col not in ("vamMovMh", "descentMovMh"):
            best_label = f"Meilleur {sort_label}"
        kpi_items.append((best_label, fmt_decimal(best_val, 1) if pd.notna(best_val) else "—", None))
        if segment_type == "climb" and "vceMhPerPctHrr" in ranking.columns:
            med_vce = pd.to_numeric(ranking["vceMhPerPctHrr"], errors="coerce").median()
            if pd.notna(med_vce):
                kpi_items.append(("Efficacité médiane", f"{fmt_decimal(med_vce, 1)} m+/h/%HRR", None))
        n_anom = int(ranking["isAnomaly"].sum()) if "isAnomaly" in ranking.columns else 0
        n_excluded = int(ranking["isExcluded"].sum()) if "isExcluded" in ranking.columns else 0
        parts = ([f"{n_anom} alertes"] if n_anom else []) + ([f"{n_excluded} exclus"] if n_excluded else [])
        kpi_items.append(("Segments classés", str(len(ranking)), " · ".join(parts) or None))
    if kpi_items:
        render_kpi_row(kpi_items)

    if ranking.empty:
        st.info("Aucun segment ne correspond aux filtres sélectionnés. "
                "Essayez d'élargir le dénivelé ou de recalculer les segments.")
        return

    # --- Charts ---
    y_name = _y_name_for(metric_col, segment_type)
    title = f"Top segments — {sport_label(sport)} ({seg_label})"
    render_echarts(
        build_vam_ranking_option(ranking, metric_col=metric_col, title=title, y_name=y_name),
        height=360,
        key="climbs_ranking_bar",
    )

    if segment_type == "climb":
        if bike:
            render_power(api.store, ranking, records, bike)
        active_group = vma_group_for_sport(sport)
        active_vma = vma_by_group.get(active_group, {})
        group_climbs = svc.get_vma_group_climbs(
            athlete_id,
            active_group,
            include_excluded=include_excluded,
            include_anomalies=include_anomalies,
        )
        if not group_climbs.empty:
            render_echarts(
                build_vma_envelope_option(group_climbs, active_vma, sport=vma_group_label(active_group)),
                height=320,
                key="climbs_vma_envelope",
            )

    # --- Ranking table ---
    st.markdown("**Classement détaillé** *(rose = alerte auto à vérifier manuellement)*")
    st.dataframe(format_ranking_table(ranking, metric_col), width="stretch", hide_index=True)

    # --- Quick exclude/restore ---
    with st.expander("🚫 Exclure / Restaurer du classement", expanded=False):
        seg_options = {
            f"#{int(r['rank'])} {'⚠️ ' if bool(r.get('isAnomaly', False)) else ''}"
            f"{str(r.get('name') or r.get('activityId'))[:36]} "
            f"(seg {int(r['segmentId'])}, D+ {r.get('elevGainM', 0):.0f} m"
            f"{', ' + format_anomaly_reasons(r.get('anomalyReasons')) if bool(r.get('isAnomaly', False)) else ''})": (
                str(r["activityId"]), int(r["segmentId"])
            )
            for _, r in ranking.iterrows()
        }
        chosen = st.selectbox("Segment", list(seg_options.keys()), key="climbs_page_excl_seg")
        act_id, seg_id = seg_options[chosen]
        is_excl = (act_id, seg_id) in svc.excluded_keys(athlete_id)
        reason = st.text_input("Raison (optionnel)", key="climbs_page_excl_reason")
        if st.button("✅ Restaurer" if is_excl else "🚫 Exclure", key="climbs_page_excl_btn", width="stretch"):
            if is_excl:
                svc.restore_segment(athlete_id, act_id, seg_id)
                action = "restore"
            else:
                svc.exclude_segment(athlete_id, act_id, seg_id, reason=reason or "manual")
                action = "exclude"
            api.telemetry.track(
                "climbs.exclude_toggle",
                action,
                module_id="climbs",
                athlete_id=athlete_id,
                metadata={"activity_id": act_id, "segment_id": seg_id, "source": "page"},
            )
            st.toast("Segment restauré." if action == "restore" else "Segment exclu.")
            st.rerun()
