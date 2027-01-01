"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Climbs & Ranking page (<= 240 lines): per-sport climb/descent ranking,
VMA montée estimation, D+ bucket filters, and persistent segment exclusions.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import streamlit as st

from core.sports import sport_label
from core.ui.components import render_kpi_row, select_athlete
from core.ui.echarts import render_echarts
from modules.climbs.charts import build_vam_ranking_option, build_vma_envelope_option
from modules.climbs.segmentation import CLIMB_SPORTS
from modules.climbs.service import ClimbsService
from utils.formatting import fmt_decimal

_SPORT_OPTIONS = list(CLIMB_SPORTS)
_SEGMENT_TYPES = {"Montées (m+/h)": "climb", "Descentes (m-/h)": "descent"}
_D_PLUS_BUCKETS = {
    "Tous": (0.0, None),
    "< 300 m": (0.0, 300.0),
    "300 – 700 m": (300.0, 700.0),
    "> 700 m": (700.0, None),
}
_SORT_METRICS = {
    "VAM mobile (m+/h)": "vamMovMh",
    "Efficacité cardiaque (m+/h/%HRR)": "vceMhPerPctHrr",
    "D+ / D- (m)": "elevGainM",
    "W/kg estimé": "wKgEst",
}


def _sort_metrics_for(sport: str, segment_type: str) -> dict[str, str]:
    """Return available sort metrics for the sport & segment type."""
    metrics = {"VAM mobile (m+/h)" if segment_type == "climb" else "VAM descente (m-/h)":
               "vamMovMh" if segment_type == "climb" else "descentMovMh"}
    if segment_type == "climb":
        metrics["Efficacité cardiaque (m+/h/%HRR)"] = "vceMhPerPctHrr"
    metrics["D+ / D- (m)"] = "elevGainM" if segment_type == "climb" else "elevLossM"
    if sport == "RIDE" and segment_type == "climb":
        metrics["W/kg estimé"] = "wKgEst"
    return metrics


def _metric_col_for(segment_type: str, sort_label: str, sort_map: dict[str, str]) -> str:
    return sort_map.get(sort_label, "vamMovMh" if segment_type == "climb" else "descentMovMh")


def _y_name_for(metric_col: str, segment_type: str) -> str:
    if metric_col in ("vamMovMh", "descentMovMh"):
        return "m+/h" if segment_type == "climb" else "m-/h"
    if metric_col == "vceMhPerPctHrr":
        return "m+/h par %HRR"
    if metric_col == "wKgEst":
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
    sport = c1.selectbox(
        "Sport", _SPORT_OPTIONS, format_func=sport_label, key="climbs_sport"
    )
    seg_label = c2.selectbox(
        "Type de segment", list(_SEGMENT_TYPES.keys()), key="climbs_seg_type"
    )
    segment_type = _SEGMENT_TYPES[seg_label]
    bucket_label = c3.selectbox(
        "Dénivelé", list(_D_PLUS_BUCKETS.keys()), key="climbs_bucket"
    )
    min_gain, max_gain = _D_PLUS_BUCKETS[bucket_label]

    sort_map = _sort_metrics_for(sport, segment_type)
    sort_label = c4.selectbox(
        "Trier par", list(sort_map.keys()), key="climbs_sort"
    )
    metric_col = _metric_col_for(segment_type, sort_label, sort_map)

    c5, c6, c7 = st.columns([2, 2, 3])
    include_anomalies = c5.checkbox("Inclure anomalies auto", key="climbs_inc_anom")
    include_excluded = c6.checkbox("Inclure exclus", key="climbs_inc_excl")
    if c7.button("🔄 Recalculer les segments", key="climbs_recompute", width="stretch"):
        with api.telemetry.measure(
            "climbs.recompute",
            "recompute",
            module_id="climbs",
            athlete_id=athlete_id,
            metadata={"sport": sport},
        ):
            with st.spinner("Recalcul des segments en cours…"):
                svc.ensure_athlete_climbs(athlete_id, sports=(sport,), force=True)
        st.success("Segments recalculés.")
        st.rerun()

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

    # --- VMA summary (climbs only) ---
    vma_summary: Optional[dict[str, Any]] = None
    if segment_type == "climb":
        vma_summary = svc.get_sport_vma_summary(athlete_id, sport)

    # --- KPI row ---
    kpi_items: list[tuple[str, str, Any]] = []
    if vma_summary and vma_summary.get("vma_mh"):
        conf = vma_summary.get("confidence", "?")
        vma_kmh = vma_summary.get("vma_kmh_eq")
        sub = f"{fmt_decimal(vma_kmh, 1)} km/h-eq · {conf}" if vma_kmh else conf
        kpi_items.append(("VMA montée est.", f"{fmt_decimal(vma_summary['vma_mh'], 0)} m+/h", sub))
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
        n_excluded = int(ranking["isExcluded"].sum()) if "isExcluded" in ranking.columns else 0
        kpi_items.append(("Segments classés", str(len(ranking)), f"{n_excluded} exclus" if n_excluded else None))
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

    if segment_type == "climb" and vma_summary:
        # Build envelope from all climbs (not just filtered ranking)
        all_climbs = svc.ensure_athlete_climbs(athlete_id, sports=(sport,))
        if not all_climbs.empty:
            excluded = svc.excluded_keys(athlete_id)
            all_climbs = all_climbs.copy()
            all_climbs["isExcluded"] = [
                (str(a), int(s)) in excluded
                for a, s in zip(all_climbs["activityId"], all_climbs["segmentId"])
            ]
            render_echarts(
                build_vma_envelope_option(all_climbs, vma_summary, sport=sport_label(sport)),
                height=320,
                key="climbs_vma_envelope",
            )

    # --- Ranking table ---
    st.markdown("**Classement détaillé**")
    display_cols = ["rank", "name", "startTime", "distanceKm", "elevGainM", "elevLossM",
                    "movingSec", metric_col, "meanHrr", "isExcluded", "isAnomaly"]
    display_cols = [c for c in display_cols if c in ranking.columns]
    display_df = ranking[display_cols].copy()
    rename_map = {
        "rank": "#", "name": "Activité", "startTime": "Date", "distanceKm": "Dist (km)",
        "elevGainM": "D+ (m)", "elevLossM": "D- (m)", "movingSec": "Temps (s)",
        "meanHrr": "%HRR", "isExcluded": "Exclu", "isAnomaly": "Anomalie",
        "vamMovMh": "m+/h", "descentMovMh": "m-/h", "vceMhPerPctHrr": "m+/h/%HRR",
        "wKgEst": "W/kg",
    }
    display_df = display_df.rename(columns=rename_map)
    if "Temps (s)" in display_df.columns:
        display_df["Temps (s)"] = (pd.to_numeric(display_df["Temps (s)"], errors="coerce") / 60.0).round(1)
        display_df = display_df.rename(columns={"Temps (s)": "Temps (min)"})
    if "%HRR" in display_df.columns:
        display_df["%HRR"] = (pd.to_numeric(display_df["%HRR"], errors="coerce") * 100.0).round(0)
    st.dataframe(display_df, width="stretch", hide_index=True)

    # --- Quick exclude/restore ---
    with st.expander("🚫 Exclure / Restaurer du classement", expanded=False):
        if ranking.empty:
            st.caption("Aucun segment à exclure.")
        else:
            seg_options = {
                f"#{int(r['rank'])} — {str(r.get('name') or r.get('activityId'))[:40]} "
                f"(seg {int(r['segmentId'])}, D+ {r.get('elevGainM', 0):.0f} m)": (
                    str(r["activityId"]), int(r["segmentId"])
                )
                for _, r in ranking.iterrows()
            }
            chosen = st.selectbox("Segment", list(seg_options.keys()), key="climbs_page_excl_seg")
            act_id, seg_id = seg_options[chosen]
            excluded = svc.excluded_keys(athlete_id)
            is_excl = (act_id, seg_id) in excluded
            reason = st.text_input("Raison (optionnel)", key="climbs_page_excl_reason")
            btn_label = "✅ Restaurer" if is_excl else "🚫 Exclure"
            if st.button(btn_label, key="climbs_page_excl_btn", width="stretch"):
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
