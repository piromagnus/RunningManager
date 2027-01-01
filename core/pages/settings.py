"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core Settings page: Module toggles (enable/disable), Coach parameters,
DuckDB/Parquet maintenance + portable CSV export, and Integrations slot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import streamlit as st

from core.metrics import MetricsEngine
from core.pages.integrity_view import render_integrity_block
from core.pages.telemetry_view import render_telemetry_tab
from core.sports import (
    CANONICAL_SPORT_ORDER,
    load_configured_default_sports,
    resolve_series_sports,
    serialize_sports_config_value,
    sort_sport_codes,
    sport_label,
)
from core.storage.duckdb_store import PARQUET_DATASETS
from core.ui.components import render_slot_sections, select_athlete
from persistence.repositories import SettingsRepo
from utils.coercion import coerce_float, coerce_int

_CATEGORY_LABELS = {
    "core_view": "Vues principales",
    "analysis": "Analyses avancées",
    "coaching": "Coaching & planification",
    "integration": "Intégrations & imports",
}


def _render_modules_tab(api: Any) -> None:
    st.caption(
        "Activez ou désactivez chaque module à chaud. Désactiver un module le retire "
        "de la navigation, de ses onglets/actions injectés et des calculs automatiques post-import."
    )
    manifests = api.registry.all_manifests()
    all_ids = [m.id for m in manifests]

    p1, p2, _ = st.columns([1, 1, 3])
    if p1.button("Tout activer", width="stretch"):
        api.registry.set_preset(all_ids, preset_name="all")
        st.rerun()
    if p2.button("Mode essentiel", width="stretch"):
        api.registry.set_preset(
            ["activities", "dashboard", "integrations_strava", "integrations_garmin"],
            preset_name="essential",
        )
        st.rerun()

    by_cat: Dict[str, list] = {}
    for m in manifests:
        by_cat.setdefault(m.category, []).append(m)

    for cat in ("core_view", "analysis", "coaching", "integration"):
        group = by_cat.get(cat, [])
        if not group:
            continue
        st.markdown(f"#### {_CATEGORY_LABELS.get(cat, cat)}")
        for manifest in group:
            raw_on = api.registry.raw_enabled_flag(manifest.id)
            missing_deps = api.registry.missing_dependencies(manifest.id)
            deps_note = f" — ⚠️ Dépend de : {', '.join(missing_deps)}" if missing_deps and raw_on else ""
            c_left, c_right = st.columns([4, 1])
            c_left.markdown(
                f"**{manifest.icon} {manifest.name}** `{manifest.id}`  \n"
                f"<span style='font-size:0.84rem;color:#94A3B8;'>{manifest.description}{deps_note}</span>",
                unsafe_allow_html=True,
            )
            toggled = c_right.toggle(
                "Actif",
                value=raw_on,
                key=f"mod_toggle_{manifest.id}",
                label_visibility="collapsed",
            )
            if toggled != raw_on:
                api.registry.set_enabled(manifest.id, toggled)
                st.rerun()


def _render_coach_and_data_tab(api: Any, athlete_id: str | None) -> None:
    settings_repo = SettingsRepo(api.store)
    existing = settings_repo.get("coach-1") or {}

    st.markdown("#### Paramètres Coach")
    with st.form("coach_settings_form"):
        c1, c2, c3 = st.columns(3)
        dist_eq = c1.number_input(
            "Facteur DistEq (km / m D+)",
            min_value=0.0,
            max_value=0.1,
            value=float(coerce_float(existing.get("distanceEqFactor"), 0.01)),
            step=0.001,
            format="%.4f",
        )
        bike_dist = c2.number_input(
            "Vélo DistEq (km)",
            min_value=0.0,
            max_value=2.0,
            value=float(coerce_float(existing.get("bikeEqDistance"), 0.25)),
            step=0.05,
        )
        bike_asc = c3.number_input(
            "Vélo DistEq (D+)",
            min_value=0.0,
            max_value=0.1,
            value=float(coerce_float(existing.get("bikeEqAscent"), 0.005)),
            step=0.001,
            format="%.4f",
        )
        c4, c5, c6 = st.columns(3)
        ski_dist = c4.number_input(
            "Ski DistEq (km)",
            min_value=0.0,
            max_value=2.0,
            value=float(coerce_float(existing.get("skiEqDistance"), 0.5)),
            step=0.05,
        )
        ski_asc = c5.number_input(
            "Ski DistEq (D+)",
            min_value=0.0,
            max_value=0.1,
            value=float(coerce_float(existing.get("skiEqAscent"), 0.01)),
            step=0.001,
            format="%.4f",
        )
        strava_days = c6.number_input(
            "Fenêtre synchro Strava (jours)",
            min_value=1,
            max_value=365,
            value=int(coerce_int(existing.get("stravaSyncDays"), 14)),
        )
        acts_df = api.store.read_csv("activities.csv")
        observed_sports = resolve_series_sports(acts_df).tolist() if not acts_df.empty else []
        sport_options = sort_sport_codes([*CANONICAL_SPORT_ORDER, *observed_sports])
        cur_default_sports = [s for s in load_configured_default_sports(api) if s in sport_options]
        selected_default_sports = st.multiselect(
            "Sports sélectionnés par défaut (Analytics, Dashboard, Activités)",
            options=sport_options,
            default=cur_default_sports,
            format_func=sport_label,
            help="Les autres sports restent visibles dans l'histogramme « Autres sports filtrés ».",
        )
        if st.form_submit_button("Enregistrer les réglages", type="primary"):
            payload = dict(existing)
            payload.update(
                {
                    "coachId": "coach-1",
                    "distanceEqFactor": dist_eq,
                    "bikeEqDistance": bike_dist,
                    "bikeEqAscent": bike_asc,
                    "skiEqDistance": ski_dist,
                    "skiEqAscent": ski_asc,
                    "stravaSyncDays": int(strava_days),
                    "analyticsActivityTypes": serialize_sports_config_value(selected_default_sports),
                }
            )
            settings_repo.update("coach-1", payload)
            api.telemetry.track(
                "settings.save_coach",
                "save",
                module_id="core",
                metadata={"default_sports_count": len(selected_default_sports)},
            )
            st.success("Réglages enregistrés.")

    st.markdown("#### Moteur DuckDB + Parquet & Maintenance")
    stats = api.store.storage_stats()
    st.caption(
        f"Base : `{api.config.duckdb_path.name}` ({stats['duckdb_mb']} Mo) · "
        f"Parquet ZSTD ({stats['parquet_mb']} Mo) · Datasets : {', '.join(stats['parquet_datasets']) or 'aucun'}"
    )
    b1, b2, b3, b4 = st.columns(4)
    engine = MetricsEngine(api)
    if b1.button("Recalculer métriques manquantes", disabled=not athlete_id, width="stretch"):
        assert athlete_id is not None
        with api.telemetry.measure(
            "settings.recompute_missing", "recompute", module_id="core", athlete_id=athlete_id
        ) as meta:
            ids = engine.recompute_missing(athlete_id)
            meta["recomputed"] = len(ids)
        st.success(f"{len(ids)} activité(s) recalculée(s).")
    if b2.button("Tout recalculer", width="stretch"):
        with api.telemetry.measure(
            "settings.recompute_all", "recompute", module_id="core", athlete_id=athlete_id or ""
        ):
            with st.spinner("Recalcul global en cours..."):
                engine.recompute_all(athlete_id=athlete_id)
        st.success("Toutes les métriques ont été recalculées.")
    if b3.button("Compacter Parquet ZSTD", width="stretch"):
        with api.telemetry.measure("settings.compact_parquet", "compact", module_id="core"):
            for ds in PARQUET_DATASETS.values():
                api.store.compact_dataset_to_parquet(ds)
        st.success("Datasets Parquet compactés.")
    if b4.button("Exporter CSV portable", width="stretch"):
        export_dir = Path(api.config.data_dir) / "portable_export_csv"
        with api.telemetry.measure("settings.export_csv", "export", module_id="core") as meta:
            res = api.store.export_to_csv(export_dir, include_timeseries=False)
            meta["tables"] = int(res.get("tables_exported", 0))
        st.success(f"{res['tables_exported']} tables exportées vers `{export_dir}` (sans secrets).")
    render_integrity_block(api)


def render_settings_page(api: Any) -> None:
    """Render core Settings page with module activation, data tools, integrations, and telemetry."""
    st.title("Settings")
    athlete_id = select_athlete(api, key="settings_athlete_id")

    tab_mod, tab_data, tab_int, tab_tel = st.tabs(
        ["🧩 Modules", "⚙️ Coach & Données", "🔌 Intégrations", "📊 Télémétrie"]
    )
    with tab_mod:
        _render_modules_tab(api)
    with tab_data:
        _render_coach_and_data_tab(api, athlete_id)
    with tab_int:
        contribs = api.registry.slots_for("settings.integrations")
        if not contribs:
            st.info("Aucun module d'intégration actif. Activez Strava ou Garmin dans l'onglet **Modules**.")
        else:
            render_slot_sections(api, "settings.integrations", {"athlete_id": athlete_id})
    with tab_tel:
        render_telemetry_tab(api)
