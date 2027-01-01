"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Similar Activities & Progression page (<= 240 lines): recurring GPS routes
auto-clustered from cached fingerprints with longitudinal progression
inspection, plus an ad-hoc "compare from any activity" workbench (geo /
profile / both modes with optional ±5% HRR intensity control).
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.sports import sport_label
from core.ui.components import select_athlete
from modules.similar_activities.service import SimilarActivitiesService
from modules.similar_activities.slots import MODE_LABELS, render_progression_block

MODULE_ID = "similar_activities"


def _render_cluster_inspector(
    api: Any,
    svc: SimilarActivitiesService,
    athlete_id: str,
    routes_df: pd.DataFrame,
    *,
    key_prefix: str,
) -> None:
    """Section 1 detail: longitudinal progression for one recurring route cluster."""
    options: Dict[str, str] = {
        f"{row['routeClusterId']} — {str(row['name'])[:40]} ({int(row['count'])}× {sport_label(row['sport'])})": str(
            row["routeClusterId"]
        )
        for _, row in routes_df.iterrows()
    }
    chosen = st.selectbox("Inspecter un parcours récurrent", list(options.keys()), key=f"{key_prefix}_cluster")
    cluster_id = options[chosen]
    row = routes_df[routes_df["routeClusterId"] == cluster_id].iloc[0]
    st.caption(
        f"{int(row['count'])} sorties · med {row['distanceKm']} km / {row['ascentM']} m D+ · "
        f"{row['firstDate']} → {row['lastDate']} ({int(row['spanDays'])} j) · "
        f"EF_GAP {row['firstEfGap']} → {row['lastEfGap']} (Δ {row['efDeltaPct']} %)"
    )
    members = svc.progression_for(
        athlete_id,
        list(row["activity_ids"]),
        include_decoupling=bool(st.session_state.get("similar_cluster_pahr", False)),
    )
    if members.empty:
        st.info("Métriques indisponibles pour ce parcours.")
        return
    render_progression_block(
        api,
        members,
        "",
        {},
        key_prefix=f"{key_prefix}_cl_{cluster_id}",
        note="Progression longitudinale sur les sorties de ce parcours récurrent.",
        decoupling_state_key="similar_cluster_pahr",
    )


def render_similar_activities_page(api: Any) -> None:
    """Render the Similar Activities & Progression page."""
    st.title("🔄 Activités similaires & Progression")
    athlete_id = select_athlete(api, key="similar_athlete_id")
    if not athlete_id:
        return
    svc = SimilarActivitiesService(api)
    acts = svc.activities_for(athlete_id)
    if acts.empty:
        st.info("Aucune activité pour cet athlète.")
        return

    sports = sorted(acts["sport"].unique().tolist())
    top = st.columns([3, 2])
    selected_sports = top[0].multiselect(
        "Sports",
        sports,
        default=sports,
        format_func=sport_label,
        key="similar_page_sports",
    )
    if top[1].button("Recalculer empreintes GPS", key="similar_recompute", width="stretch"):
        with api.telemetry.measure(
            "similar.recompute_fingerprints",
            "recompute",
            module_id=MODULE_ID,
            athlete_id=athlete_id,
        ):
            fp_df = svc.ensure_fingerprints(athlete_id, force=True)
        st.success(f"{len(fp_df)} empreintes GPS recalculées.")
        st.rerun()

    fp_df = svc.ensure_fingerprints(athlete_id)
    st.caption(f"{len(fp_df)} empreintes GPS en cache sur {len(acts)} activités.")

    st.header("1️⃣ Parcours récurrents détectés (GPS)")
    routes = svc.list_recurring_routes(athlete_id, sport=selected_sports or None)
    if routes.empty:
        st.info("Aucun parcours récurrent détecté (≥ 2 sorties sur le même tracé).")
    else:
        st.dataframe(routes.drop(columns=["activity_ids"]), width="stretch", hide_index=True)
        _render_cluster_inspector(api, svc, athlete_id, routes, key_prefix="similar_page")

    st.header("2️⃣ Comparer depuis n'importe quelle activité")
    pool = acts[acts["sport"].isin(selected_sports)] if selected_sports else acts
    pool = pool.sort_values("startTime", ascending=False)
    options: Dict[str, str] = {}
    for _, r in pool.head(200).iterrows():
        date = str(r.get("startTime") or "")[:10]
        label = f"{r.get('name') or 'Activité'} — {date} ({sport_label(r.get('sport'))})"
        options[label] = str(r["activityId"])
    if not options:
        st.info("Aucune activité dans la sélection de sports.")
        return
    cols = st.columns([3, 2, 2])
    chosen_label = cols[0].selectbox("Activité de référence", list(options.keys()), key="similar_page_target")
    mode_label = cols[1].radio(
        "Mode",
        [label for label, _ in MODE_LABELS],
        horizontal=True,
        key="similar_page_mode",
    )
    same_intensity = cols[2].checkbox("Même intensité (±5% HRR)", key="similar_page_intensity")
    api.telemetry.track_value_change(
        "similar_page_mode", mode_label, feature="similar.mode_change", module_id=MODULE_ID
    )
    api.telemetry.track_value_change(
        "similar_page_intensity", bool(same_intensity), feature="similar.mode_change", module_id=MODULE_ID
    )
    target_id = options[chosen_label]
    mode = next(code for label, code in MODE_LABELS if label == mode_label)
    result = svc.find_similar(
        athlete_id,
        target_id,
        mode=mode,
        same_intensity=bool(same_intensity),
        include_decoupling=bool(st.session_state.get("similar_page_pahr", False)),
    )
    note = f"{result['comparability_note']} Requête : {result['query_ms']:.0f} ms."
    render_progression_block(
        api,
        result["matches"],
        target_id,
        result["trends"],
        key_prefix="similar_page_cmp",
        note=note,
        decoupling_state_key="similar_page_pahr",
    )
