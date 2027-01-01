"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core tabs of the Activity Detail page: timeseries charts, GPS map and laps.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pydeck as pdk
import streamlit as st

from core.ui.echarts import render_echarts
from modules.activities.charts import build_elevation_option, build_timeseries_option
from utils.formatting import fmt_decimal, format_duration


def _render_gps_map(ts_df: pd.DataFrame) -> None:
    if ts_df.empty or not {"lat", "lon"}.issubset(ts_df.columns):
        st.info("Aucune trace GPS exploitable pour cette activité.")
        return
    coords = ts_df[["lat", "lon"]].apply(pd.to_numeric, errors="coerce").dropna()
    coords = coords[coords["lat"].between(-90, 90) & coords["lon"].between(-180, 180)]
    if len(coords) < 2:
        st.info("Trace GPS insuffisante (< 2 points).")
        return
    path_data = [{"path": coords[["lon", "lat"]].values.tolist()}]
    layer = pdk.Layer(
        "PathLayer",
        data=path_data,
        get_path="path",
        get_color=[249, 115, 22],
        width_scale=4,
        width_min_pixels=3,
    )
    view = pdk.ViewState(
        latitude=float(coords["lat"].mean()),
        longitude=float(coords["lon"].mean()),
        zoom=12,
    )
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view))


def render_overview_tab(ts_df: pd.DataFrame, activity_id: str, sport: str, *, expected: bool) -> None:
    """Show the series, elevation and map. `expected` is True when the activity was imported with a series."""
    if ts_df.empty:
        if expected:
            st.error(
                "La série temporelle de cette activité est introuvable alors qu'elle a été importée. "
                "Lancez la réparation dans Settings → Coach & Données → Intégrité des données."
            )
        else:
            st.info("Aucune série temporelle enregistrée pour cette activité.")
        return
    render_echarts(build_timeseries_option(ts_df), height=320, key=f"ts_{activity_id}")
    render_echarts(build_elevation_option(ts_df, sport=sport), height=260, key=f"el_{activity_id}")
    with st.expander("🗺️ Carte GPS", expanded=False):
        _render_gps_map(ts_df)


def _format_pace(speed_kmh: Any) -> str:
    speed = pd.to_numeric(speed_kmh, errors="coerce")
    if pd.isna(speed) or speed <= 0:
        return "—"
    seconds = round(3600.0 / float(speed))
    return f"{seconds // 60}:{seconds % 60:02d}"


def build_laps_table(laps_df: pd.DataFrame) -> pd.DataFrame:
    """Return the laps formatted for display, one row per lap."""

    def _number(column: str, digits: int) -> list[str]:
        values = pd.to_numeric(laps_df.get(column, pd.Series(index=laps_df.index, dtype=float)), errors="coerce")
        return [fmt_decimal(float(v), digits) if pd.notna(v) else "—" for v in values]

    durations = pd.to_numeric(laps_df["timeSec"], errors="coerce")
    return pd.DataFrame(
        {
            "Tour": laps_df["lapIndex"].astype(int).to_numpy(),
            "Distance (km)": _number("distanceKm", 2),
            "Temps": [format_duration(float(v), include_seconds=True) if pd.notna(v) else "—" for v in durations],
            "Allure (min/km)": [_format_pace(v) for v in laps_df["avgSpeedKmh"]],
            "Vitesse (km/h)": _number("avgSpeedKmh", 1),
            "D+ (m)": _number("ascentM", 0),
            "FC moy.": _number("avgHr", 0),
            "FC max": _number("maxHr", 0),
        }
    )


def render_laps_tab(api: Any, activity_id: str) -> None:
    """Show the laps recorded by the watch."""
    laps_df = api.store.read_activity_dataset("laps", activity_id)
    if laps_df.empty:
        st.info("Aucun tour enregistré. Les tours Garmin sont récupérés à la prochaine synchronisation.")
        return
    st.dataframe(build_laps_table(laps_df.sort_values("lapIndex")), width="stretch", hide_index=True)
