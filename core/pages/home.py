"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core Home page: 1-tap mobile/desktop launcher, storage health, active modules, and env.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import streamlit as st

from core.config import redact
from core.ui.components import render_kpi_row


def render_home_page(api: Any) -> None:
    """Render the RunningManager home page."""
    st.title("Running Manager")
    st.caption("Architecture modulaire · DuckDB + Parquet ZSTD · Apache ECharts")

    manifests = api.registry.all_manifests()
    active_count = sum(1 for m in manifests if api.registry.is_enabled(m.id))
    stats = api.store.storage_stats()
    acts_df = api.store.read_csv("activities.csv")
    ath_df = api.store.read_csv("athlete.csv")

    render_kpi_row(
        [
            ("Athlètes", str(len(ath_df)), None),
            ("Activités", str(len(acts_df)), "Indexées dans DuckDB"),
            ("Modules actifs", f"{active_count} / {len(manifests)}", "Gérables dans Settings"),
            ("Stockage", f"{stats['total_mb']} Mo", f"DuckDB {stats['duckdb_mb']} · Parquet {stats['parquet_mb']}"),
        ]
    )

    # 1-tap Quick Launcher for primary active pages (ideal on mobile)
    page_map = st.session_state.get("_page_map") or {}
    quick_targets: List[Tuple[str, str]] = [
        ("dashboard", "📊 Dashboard"),
        ("activities", "🏃 Activités"),
        ("analytics", "📈 Analytics"),
        ("climbs", "🧗 Montées"),
        ("similar_activities", "🔄 Similaires"),
        ("planner", "📅 Planner"),
        ("race_pacing", "⛰️ Race Pacing"),
        ("settings", "⚙️ Settings"),
    ]
    available = [(pid, lbl) for pid, lbl in quick_targets if pid in page_map]
    if available:
        st.subheader("Accès rapide")
        for row_start in range(0, len(available), 3):
            chunk = available[row_start : row_start + 3]
            cols = st.columns(len(chunk))
            for col, (pid, lbl) in zip(cols, chunk):
                if col.button(lbl, key=f"home_go_{pid}", width="stretch"):
                    api.telemetry.track(
                        "home.quick_nav",
                        "click",
                        category="navigation",
                        module_id="core",
                        metadata={"target": pid},
                    )
                    st.switch_page(page_map[pid])

    with st.expander(f"Modules installés ({active_count}/{len(manifests)} actifs)", expanded=False):
        for row_start in range(0, len(manifests), 3):
            chunk = manifests[row_start : row_start + 3]
            cols = st.columns(len(chunk))
            for col, manifest in zip(cols, chunk):
                enabled = api.registry.is_enabled(manifest.id)
                badge = "Actif" if enabled else "Désactivé"
                with col:
                    st.markdown(
                        f'<div class="rm-card">'
                        f"<strong>{manifest.icon} {manifest.name}</strong> "
                        f'<span class="rm-badge">{badge}</span>'
                        f'<div style="font-size:0.84rem;color:#94A3B8;margin-top:6px;">'
                        f"{manifest.description}</div></div>",
                        unsafe_allow_html=True,
                    )

    with st.expander("Environnement (sanitized)", expanded=False):
        cfg = api.config
        st.write(
            {
                "DATA_DIR": str(cfg.data_dir),
                "DUCKDB": str(cfg.duckdb_path),
                "PARQUET_DATASETS": stats["parquet_datasets"],
                "STRAVA_CLIENT_ID": redact(cfg.strava_client_id),
                "STRAVA_REDIRECT_URI": cfg.strava_redirect_uri or "",
                "GARMIN_DOMAIN": cfg.garmin_domain,
                "DEFAULT_ANALYTICS_SPORTS": list(cfg.default_analytics_sports),
            }
        )
