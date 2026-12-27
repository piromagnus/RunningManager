"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core Home page: quick overview of active modules, storage health, and env.
"""

from __future__ import annotations

from typing import Any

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

    st.subheader("Modules installés")
    cols = st.columns(3)
    for idx, manifest in enumerate(manifests):
        enabled = api.registry.is_enabled(manifest.id)
        badge = "Actif" if enabled else "Désactivé"
        with cols[idx % 3]:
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
            }
        )
