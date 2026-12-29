"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Activities Feed page (< 220 lines): DuckDB-backed search, 6 metric sliders,
sport multiselect, row-ordered responsive grid, pagination, and planner slot.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import pandas as pd
import streamlit as st

from core.sports import load_configured_default_sports, sort_sport_codes, sport_label
from core.ui.components import render_kpi_row, render_slot_sections, select_athlete
from modules.activities.service import FastActivityFeedService
from utils.formatting import fmt_decimal, fmt_km, fmt_m, format_duration


def _metric_slider(
    col: Any, label: str, series: pd.Series, *, step: float, key: str
) -> Optional[Tuple[float, float]]:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return None
    raw_lo, raw_hi = float(vals.min()), float(vals.max())
    if raw_hi <= raw_lo:
        return None
    # Align bounds to step so Streamlit never warns about min/max/step mismatch
    lo = round(math.floor(raw_lo / step) * step, 6)
    hi = round(math.ceil(raw_hi / step) * step, 6)
    if hi <= lo:
        hi = round(lo + step, 6)
    sel = col.slider(label, min_value=lo, max_value=hi, value=(lo, hi), step=step, key=key)
    return sel if (sel[0] > lo or sel[1] < hi) else None


def render_activities_page(api: Any) -> None:
    """Render the Activities feed page."""
    st.title("Activités")
    athlete_id = select_athlete(api, key="activities_athlete_id")
    if not athlete_id:
        return

    feed_service = FastActivityFeedService(api.store)
    full_df = feed_service.get_feed_df(athlete_id)
    if full_df.empty:
        st.info("Aucune activité enregistrée. Importez une archive ou synchronisez dans Settings.")
        return

    @st.fragment
    def _feed_fragment() -> None:
        v = st.session_state.get("act_filter_v", 0)
        sports_all = sort_sport_codes(full_df["sportType"].dropna().unique().tolist())
        configured = set(load_configured_default_sports(api))
        defaults = [s for s in sports_all if s in configured]

        query = st.text_input(
            "Rechercher par nom",
            key=f"act_q_{v}",
            placeholder="Rechercher une sortie (ex: Belledonne, VMA)...",
            label_visibility="collapsed",
        )

        with st.expander("Filtres (sports & métriques)", expanded=False):
            f1, f2 = st.columns([4, 1])
            selected_sports = f1.multiselect(
                "Types d'activités",
                options=sports_all,
                default=defaults or sports_all,
                format_func=sport_label,
                key=f"act_sports_{v}",
            )
            if f2.button("Réinitialiser", key=f"act_reset_{v}", use_container_width=True):
                api.telemetry.track("activities.filter_reset", "click", module_id="activities", athlete_id=athlete_id)
                st.session_state["act_filter_v"] = v + 1
                st.rerun(scope="fragment")

            c1, c2, c3 = st.columns(3)
            dist_r = _metric_slider(c1, "Distance (km)", full_df["distanceKm"], step=0.5, key=f"f_d_{v}")
            asc_r = _metric_slider(c2, "D+ (m)", full_df["ascentM"], step=10.0, key=f"f_a_{v}")
            dur_s = full_df["movingSec"].where(full_df["movingSec"] > 0, full_df["elapsedSec"]) / 3600.0
            dur_r = _metric_slider(c3, "Durée (h)", dur_s, step=0.1, key=f"f_t_{v}")
            c4, c5, c6 = st.columns(3)
            trimp_r = _metric_slider(c4, "TRIMP", full_df["trimp"], step=1.0, key=f"f_tr_{v}")
            hr_r = _metric_slider(c5, "FC moy (bpm)", full_df["avgHr"], step=1.0, key=f"f_hr_{v}")
            deq_r = _metric_slider(c6, "DistEq (km)", full_df["distanceEqKm"], step=0.5, key=f"f_deq_{v}")

        filtered = FastActivityFeedService.filter_df(
            full_df,
            query=query,
            sport_types=set(selected_sports) if selected_sports else None,
            distance_range=dist_r,
            ascent_range=asc_r,
            duration_h_range=dur_r,
            trimp_range=trimp_r,
            hr_range=hr_r,
            dist_eq_range=deq_r,
        )

        render_kpi_row(
            [
                ("Affichées", f"{len(filtered)} / {len(full_df)}", None),
                ("Distance totale", fmt_km(float(filtered["distanceKm"].fillna(0).sum())), None),
                ("D+ total", fmt_m(float(filtered["ascentM"].fillna(0).sum())), None),
                ("TRIMP total", fmt_decimal(float(filtered["trimp"].fillna(0).sum()), 1), None),
            ]
        )

        page_size = st.session_state.get("act_limit", 24)
        visible = filtered.head(page_size).copy()
        visible["_month"] = visible["startTimeUtc"].dt.strftime("%Y-%m").fillna("Inconnu")

        for month, grp in visible.groupby("_month", sort=False):
            st.markdown(f"#### {month}")
            rows = list(grp.itertuples(index=False))
            # Row-by-row grid preserves exact chronological order when columns stack on mobile
            for row_start in range(0, len(rows), 3):
                chunk = rows[row_start : row_start + 3]
                cols = st.columns(3)
                for col, row in zip(cols, chunk):
                    with col:
                        with st.container(border=True):
                            date_lbl = (
                                row.startTimeUtc.strftime("%d/%m/%Y") if pd.notna(row.startTimeUtc) else "—"
                            )
                            st.markdown(f"**{row.name or 'Activité'}**")
                            st.caption(f"{sport_label(row.sportType)} · {date_lbl}")
                            dur = (
                                row.movingSec
                                if (pd.notna(row.movingSec) and row.movingSec > 0)
                                else (row.elapsedSec or 0)
                            )
                            st.write(
                                f"{fmt_km(row.distanceKm or 0)} · {fmt_m(row.ascentM or 0)} · "
                                f"{format_duration(int(dur))}"
                            )
                            if st.button(
                                "Ouvrir",
                                key=f"open_{row.activityId}",
                                type="primary",
                                use_container_width=True,
                            ):
                                api.telemetry.track(
                                    "activities.open_detail",
                                    "click",
                                    category="navigation",
                                    module_id="activities",
                                    athlete_id=athlete_id,
                                    metadata={"activity_id": str(row.activityId), "sport": str(row.sportType)},
                                )
                                st.session_state["selected_activity_id"] = str(row.activityId)
                                st.session_state["activity_detail_id"] = str(row.activityId)
                                st.switch_page(st.session_state["_page_map"]["activity_detail"])

        if len(filtered) > page_size:
            if st.button("Charger plus", use_container_width=True):
                api.telemetry.track(
                    "activities.load_more",
                    "click",
                    module_id="activities",
                    athlete_id=athlete_id,
                    metadata={"new_limit": page_size + 24},
                )
                st.session_state["act_limit"] = page_size + 24
                st.rerun(scope="fragment")

    _feed_fragment()

    # Optional slot (e.g. planner unlinked sessions)
    render_slot_sections(api, "activities.footer", {"athlete_id": athlete_id})
