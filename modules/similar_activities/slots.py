"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Slot renderers and EventBus hook for the Similar Activities module:
`activity.detail.tabs` comparison tab (mode radio, ±5% HRR intensity toggle,
KPI row, metric selector, progression charts, matched-outings table with
quick-open) and the `ActivitiesImported` incremental fingerprint hook.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from core.events import ActivitiesImported, DomainEvent
from core.ui.components import render_kpi_row
from core.ui.echarts import render_echarts
from modules.similar_activities.charts import (
    build_decoupling_bar_option,
    build_progression_chart_option,
    build_speed_vs_hr_shift_option,
)
from modules.similar_activities.progression import compute_longitudinal_trend
from modules.similar_activities.service import SimilarActivitiesService

LOGGER = logging.getLogger(__name__)

MODULE_ID = "similar_activities"

MODE_LABELS: Tuple[Tuple[str, str], ...] = (
    ("Les deux", "both"),
    ("Parcours GPS identique", "geo"),
    ("Profil (distance + D+)", "profile"),
)

PROGRESSION_METRICS: Tuple[Tuple[str, str], ...] = (
    ("gapSpeedKmh", "Vitesse éq. Minetti"),
    ("efGap", "Efficacité aérobie (EF)"),
    ("isoHrSpeedKmh", "Vitesse Iso-FC"),
    ("speedKmh", "Vitesse brute"),
    ("avgHr", "FC moyenne (bpm)"),
    ("vamMh", "VAM (m+/h)"),
    ("paHrPct", "Découplage Pa:HR (%)"),
)

_DIRECTION_LABELS = {
    "improving": "📈 En progression",
    "declining": "📉 En régression",
    "stable": "→ Stable",
    "insufficient": "Signal insuffisant",
}


def _pct(value: Any, digits: int = 1) -> str:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(parsed):
        return "—"
    return f"{parsed:+.{digits}f} %"


def _num_cell(value: Any, fmt: str = "{:.1f}", suffix: str = "") -> str:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(parsed):
        return "—"
    return fmt.format(parsed) + suffix


def _col(df: pd.DataFrame, name: str, default: Any = np.nan) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def _trend_for(matches: pd.DataFrame, trends: Dict[str, Any], metric_col: str, current_id: str) -> Dict[str, Any]:
    trend = trends.get(metric_col)
    if isinstance(trend, dict) and trend.get("n"):
        return trend
    return compute_longitudinal_trend(matches, metric_col, current_activity_id=current_id)


def render_progression_block(
    api: Any,
    matches: pd.DataFrame,
    current_id: str,
    trends: Dict[str, Any],
    *,
    key_prefix: str,
    note: Optional[str] = None,
    show_open_buttons: bool = True,
    decoupling_state_key: Optional[str] = None,
) -> None:
    """Shared KPIs + metric selector + charts + matched-outings table block.

    ``decoupling_state_key`` enables on-demand Pa:HR computation: when no
    decoupling data is present, a button stores ``True`` under that session
    key and reruns so the caller re-queries with ``include_decoupling=True``.
    """
    if matches.empty:
        st.info("Aucune activité comparable trouvée avec ces critères.")
        return
    if "isCurrent" in matches.columns:
        comparable = matches[~matches["isCurrent"].fillna(False).astype(bool)]
    else:
        comparable = matches
    speed_trend = _trend_for(matches, trends, "gapSpeedKmh", current_id)
    ef_trend = _trend_for(matches, trends, "efGap", current_id)
    direction = str(speed_trend.get("direction") or "insufficient")
    render_kpi_row(
        [
            ("Sorties comparables", str(len(comparable)), None),
            ("Δ Vitesse éq. vs médiane", _pct(speed_trend.get("delta_vs_median_pct")), f"n={speed_trend.get('n', 0)}"),
            ("Δ Efficacité (EF)", _pct(ef_trend.get("delta_vs_median_pct")), None),
            (
                "Tendance",
                _DIRECTION_LABELS.get(direction, direction),
                "CI exclut 0" if speed_trend.get("significant") else "CI inclut 0 / n insuffisant",
            ),
        ]
    )
    if note:
        st.caption(note)
    if comparable.empty:
        st.info("Aucune sortie comparable (hors séance actuelle).")
        return

    metric_labels = [label for _, label in PROGRESSION_METRICS]
    chosen_label = st.selectbox(
        "Métrique de progression",
        metric_labels,
        key=f"{key_prefix}_metric",
        help=(
            "La tendance utilise l'estimateur robuste de Theil-Sen (médiane des pentes entre "
            "paires de sorties, insensible aux valeurs extrêmes). Une direction n'est affichée "
            "que si n ≥ 5 sorties sur ≥ 8 semaines et que l'IC 95 % exclut 0."
        ),
    )
    metric_col = next(col for col, label in PROGRESSION_METRICS if label == chosen_label)
    trend = _trend_for(matches, trends, metric_col, current_id)
    render_echarts(
        build_progression_chart_option(matches, current_id, metric_col, chosen_label, trend),
        height=320,
        key=f"{key_prefix}_prog_{metric_col}",
    )
    render_echarts(
        build_speed_vs_hr_shift_option(matches, current_id),
        height=300,
        key=f"{key_prefix}_shift",
    )
    has_pa_hr = "paHrPct" in matches.columns and bool(matches["paHrPct"].notna().any())
    if has_pa_hr:
        with st.expander("Découplage Pa:HR (sorties longues ≥ 45 min)", expanded=False):
            st.caption(
                "Pa:HR = perte d'efficacité aérobie (vitesse éq. / FC) entre la 1ʳᵉ et la 2ᵉ moitié "
                "d'une sortie longue. < 5 % = bonne endurance aérobie ; > 10 % = dérive cardiaque marquée."
            )
            render_echarts(
                build_decoupling_bar_option(matches, current_id),
                height=260,
                key=f"{key_prefix}_decoupling",
            )
    elif decoupling_state_key:
        with st.expander("Découplage Pa:HR (sorties longues ≥ 45 min)", expanded=False):
            st.caption(
                "Pa:HR mesure la dérive cardiaque (perte de vitesse éq. / FC entre la 1ʳᵉ et la 2ᵉ moitié "
                "d'une sortie ≥ 45 min ; < 5 % = bonne durabilité aérobie). Calcul à la demande."
            )
            if st.button("Calculer le découplage Pa:HR", key=f"{key_prefix}_pahr_btn", width="stretch"):
                st.session_state[decoupling_state_key] = True
                st.rerun()

    show = comparable.copy()
    show["_date"] = pd.to_datetime(_col(show, "startTime"), errors="coerce", format="mixed", utc=True)
    show = show.sort_values("_date", ascending=False)
    table = pd.DataFrame(
        {
            "Date": show["_date"].dt.strftime("%d/%m/%Y"),
            "Nom": _col(show, "name", "").fillna("").astype(str).str.slice(0, 42),
            "Badge": _col(show, "matchBadge", "").fillna("").astype(str),
            "Sens": _col(show, "direction", "").fillna("").astype(str),
            "Score %": _col(show, "similarityScore").map(lambda v: _num_cell(v, "{:.0f}")),
            "Dist": _col(show, "distanceKm").map(lambda v: _num_cell(v, "{:.1f}", " km")),
            "D+": _col(show, "ascentM").map(lambda v: _num_cell(v, "{:.0f}", " m")),
            "Vit. éq.": _col(show, "gapSpeedKmh").map(lambda v: _num_cell(v, "{:.1f}", " km/h")),
            "FC": _col(show, "avgHr").map(lambda v: _num_cell(v, "{:.0f}", " bpm")),
            "%HRR": _col(show, "hrr").map(lambda v: _num_cell(v * 100 if pd.notna(v) else np.nan, "{:.0f}", " %")),
            "EF": _col(show, "efGap").map(lambda v: _num_cell(v, "{:.3f}")),
            "Pa:HR": _col(show, "paHrPct").map(lambda v: _num_cell(v, "{:.1f}", " %")),
        }
    )
    st.dataframe(table, width="stretch", hide_index=True)

    if show_open_buttons and "activityId" in show.columns:
        with st.expander("📂 Ouvrir une activité comparable", expanded=False):
            for _, row in show.head(10).iterrows():
                aid = str(row["activityId"])
                date_label = row["_date"].strftime("%d/%m/%Y") if pd.notna(row["_date"]) else "date inconnue"
                label = f"{str(row.get('name') or 'Activité')[:38]} — {date_label}"
                if st.button(label, key=f"{key_prefix}_open_{aid}", width="stretch"):
                    st.session_state["selected_activity_id"] = aid
                    st.session_state["activity_detail_id"] = aid
                    st.rerun()


def render_similar_activities_tab(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `activity.detail.tabs`: similar activities & progression for one activity."""
    activity_id = str(ctx.get("activity_id") or "")
    if not activity_id:
        return
    detail = ctx.get("detail")
    athlete_id = str(getattr(detail, "athlete_id", "") or "") or None
    if not athlete_id:
        acts = api.store.read_csv("activities.csv")
        if not acts.empty and "activityId" in acts.columns:
            row = acts[acts["activityId"].astype(str) == activity_id]
            if not row.empty:
                athlete_id = str(row.iloc[0].get("athleteId") or "") or None
    if not athlete_id:
        st.info("Athlète introuvable pour cette activité.")
        return

    svc = SimilarActivitiesService(api)
    cols = st.columns([3, 2])
    mode_label = cols[0].radio(
        "Mode de comparaison",
        [label for label, _ in MODE_LABELS],
        index=0,
        horizontal=True,
        key=f"sim_tab_mode_{activity_id}",
    )
    same_intensity = cols[1].checkbox(
        "Même intensité (±5% HRR)",
        value=False,
        key=f"sim_tab_intensity_{activity_id}",
    )
    api.telemetry.track_value_change(
        f"sim_tab_mode_{activity_id}",
        mode_label,
        feature="similar.mode_change",
        module_id=MODULE_ID,
        metadata={"activity_id": activity_id},
    )
    api.telemetry.track_value_change(
        f"sim_tab_intensity_{activity_id}",
        bool(same_intensity),
        feature="similar.mode_change",
        module_id=MODULE_ID,
        metadata={"activity_id": activity_id, "intensity": True},
    )
    mode = next(code for label, code in MODE_LABELS if label == mode_label)

    pa_hr_key = f"sim_tab_pahr_{activity_id}"
    result = svc.find_similar(
        athlete_id,
        activity_id,
        mode=mode,
        same_intensity=bool(same_intensity),
        include_decoupling=bool(st.session_state.get(pa_hr_key, False)),
    )
    note = f"{result['comparability_note']} Requête : {result['query_ms']:.0f} ms."
    render_progression_block(
        api,
        result["matches"],
        activity_id,
        result["trends"],
        key_prefix=f"sim_tab_{activity_id}",
        note=note,
        decoupling_state_key=pa_hr_key,
    )


def on_activities_imported(api: Any, event: DomainEvent) -> None:
    """EventBus hook: incrementally fingerprint newly imported activities (fail-safe)."""
    if not isinstance(event, ActivitiesImported) or not event.activity_ids:
        return
    try:
        svc = SimilarActivitiesService(api)
        svc.ensure_fingerprints(str(event.athlete_id), activity_ids=[str(a) for a in event.activity_ids])
    except Exception:
        LOGGER.exception("Could not fingerprint imported activities")
