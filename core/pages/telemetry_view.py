"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Telemetry & Action Logs tab rendered inside the core Settings page.
Shows module usage, feature adoption (used vs never-used catalog), daily activity,
filterable recent action logs, JSONL export, and purge controls.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.ui.components import render_kpi_row
from core.ui.echarts import PALETTE, bar_chart_option, line_chart_option, render_echarts


def build_module_activity_chart(modules_df: pd.DataFrame) -> Dict[str, Any]:
    """Build stacked ECharts bar option for per-module page views, actions, and errors."""
    return bar_chart_option(
        modules_df,
        x_col="module_id",
        y_cols=[
            ("page_views", "Pages vues"),
            ("actions", "Actions"),
            ("errors", "Erreurs"),
        ],
        title="Activité par module",
        stacked=True,
        colors=[PALETTE[1], PALETTE[2], "#EF4444"],
    )


def build_daily_activity_chart(daily_df: pd.DataFrame) -> Dict[str, Any]:
    """Build ECharts line option for daily total events and actions."""
    return line_chart_option(
        daily_df,
        x_col="day",
        y_cols=[
            ("events", "Événements"),
            ("actions", "Actions"),
        ],
        title="Événements par jour",
        colors=[PALETTE[1], PALETTE[2]],
        zoom=False,
    )


def render_telemetry_tab(api: Any) -> None:
    """Render usage telemetry, unused-feature audit, and live action logs."""
    st.caption(
        "Journal local de toutes les actions (DuckDB `telemetry_events` + `data/logs/actions.jsonl`, "
        "sans secrets ni données sensibles) pour suivre l'utilisation réelle de chaque module et fonctionnalité."
    )
    c_on, c_win = st.columns([2, 2])
    cur_enabled = api.telemetry.enabled
    new_enabled = c_on.toggle("Enregistrer les actions & télémétrie", value=cur_enabled, key="tel_enabled_toggle")
    if new_enabled != cur_enabled:
        api.telemetry.set_enabled(new_enabled)
        st.rerun()

    days = c_win.selectbox(
        "Période d'analyse",
        options=[7, 30, 90, 0],
        index=1,
        format_func=lambda d: "Tout l'historique" if d == 0 else f"{d} derniers jours",
        key="tel_window_days",
    )
    summary = api.telemetry.usage_summary(days=(days or None), registry=api.registry)

    render_kpi_row(
        [
            ("Événements", str(summary["total_events"]), f"{summary['unique_sessions']} session(s)"),
            ("Pages vues", str(summary["page_views"]), f"{summary['actions_count']} actions"),
            (
                "Adoption",
                f"{summary['used_features_count']} / {summary['total_features_count']}",
                f"{summary['adoption_pct']}% du catalogue utilisé",
            ),
            ("Erreurs", str(summary["errors_count"]), f"{summary['error_rate_pct']}%"),
        ]
    )

    modules_df: pd.DataFrame = summary["modules_df"]
    daily_df: pd.DataFrame = summary["daily_df"]
    used_df: pd.DataFrame = summary["used_df"]
    unused_df: pd.DataFrame = summary["unused_df"]

    if not modules_df.empty and modules_df["events"].sum() > 0:
        st.markdown("#### Utilisation par module")
        render_echarts(build_module_activity_chart(modules_df), height=260, key="tel_mod_bar")

    if not daily_df.empty:
        st.markdown("#### Activité quotidienne")
        render_echarts(build_daily_activity_chart(daily_df), height=240, key="tel_daily_line")

    with st.expander("Détail par module (couverture & temps moyen)", expanded=True):
        st.dataframe(modules_df, use_container_width=True, hide_index=True)

    col_used, col_unused = st.columns(2)
    with col_used:
        st.markdown(f"#### ✅ Utilisées ({len(used_df)})")
        if used_df.empty:
            st.info("Aucune fonctionnalité enregistrée sur cette période.")
        else:
            st.dataframe(
                used_df[["module_id", "label", "kind", "count", "last_used"]],
                use_container_width=True,
                hide_index=True,
            )
    with col_unused:
        st.markdown(f"#### 💤 Jamais utilisées ({len(unused_df)})")
        only_active = st.checkbox("Afficher uniquement les modules actifs", value=True, key="tel_unused_active")
        view_unused = unused_df[unused_df["module_enabled"]] if (only_active and not unused_df.empty) else unused_df
        if view_unused.empty:
            st.success("Toutes les fonctionnalités actives ont été utilisées sur la période !")
        else:
            st.dataframe(
                view_unused[["module_id", "label", "kind", "feature"]],
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("#### Journal récent des actions")
    f1, f2, f3 = st.columns(3)
    mod_opts = ["Tous"] + sorted(modules_df["module_id"].tolist()) if not modules_df.empty else ["Tous"]
    f_mod = f1.selectbox("Module", mod_opts, key="tel_log_mod")
    f_cat = f2.selectbox(
        "Catégorie",
        ["Toutes", "page_view", "tab_view", "action", "navigation", "event_bus", "error"],
        key="tel_log_cat",
    )
    f_status = f3.selectbox("Statut", ["Tous", "ok", "error"], key="tel_log_status")

    logs_df = api.telemetry.recent_events(
        days=(days or None),
        module_id=None if f_mod == "Tous" else f_mod,
        category=None if f_cat == "Toutes" else f_cat,
        status=None if f_status == "Tous" else f_status,
        limit=200,
    )
    if logs_df.empty:
        st.info("Aucun événement correspondant aux filtres.")
    else:
        st.dataframe(
            logs_df[["ts_utc", "category", "module_id", "feature", "action", "status", "duration_ms", "metadata_json"]],
            use_container_width=True,
            hide_index=True,
        )

    e1, e2, e3 = st.columns(3)
    jsonl_bytes = api.telemetry.export_jsonl_bytes()
    if e1.download_button(
        "Exporter JSONL",
        data=jsonl_bytes or b"",
        file_name="running_manager_actions.jsonl",
        mime="application/x-ndjson",
        disabled=not jsonl_bytes,
        use_container_width=True,
    ):
        api.telemetry.track("settings.telemetry_export", "export", module_id="core")
    if e2.button("Purger > 90 jours", use_container_width=True):
        removed = api.telemetry.purge(older_than_days=90)
        api.telemetry.track("settings.telemetry_purge", "purge_90d", module_id="core", metadata={"removed": removed})
        st.success(f"{removed} événement(s) ancien(s) supprimé(s).")
        st.rerun()
    if e3.button("Vider tout l'historique", use_container_width=True):
        removed = api.telemetry.purge()
        api.telemetry.track(
            "settings.telemetry_purge", "purge_all", module_id="core", metadata={"removed": removed}
        )
        st.success(f"{removed} événement(s) supprimé(s).")
        st.rerun()
