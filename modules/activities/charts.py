"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts visualizations for the Activities detail view (timeseries & elevation).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from core.metrics.climb_segmentation import (
    CLIMB_SPORTS,
    compute_cumulative_distance_km,
    segment_climbs_and_descents,
)
from core.sports import normalize_sport_type
from core.ui.echarts import PALETTE, base_option, line_chart_option

_CLIMB_COLOR = "#F97316"
_DESCENT_COLOR = "#38BDF8"


def build_timeseries_option(ts_df: pd.DataFrame) -> Dict[str, Any]:
    """Multi-series ECharts timeseries chart (HR, Speed, Cadence) over distance (km)."""
    if ts_df.empty:
        return base_option(title="Timeseries")
    df = ts_df.copy()
    dist_km = compute_cumulative_distance_km(df)
    if len(dist_km) == len(df) and float(np.nanmax(dist_km)) > 0.0:
        df["_dist_km"] = np.round(dist_km, 3)
        x_col, x_name = "_dist_km", "Distance (km)"
    else:
        df["_idx"] = np.arange(len(df))
        x_col, x_name = "_idx", "Échantillons"

    series_specs = []
    if "hr" in df.columns and df["hr"].notna().any():
        series_specs.append(("hr", "FC (bpm)"))
    if "paceKmh" in df.columns and df["paceKmh"].notna().any():
        series_specs.append(("paceKmh", "Vitesse (km/h)"))
    if "cadence" in df.columns and df["cadence"].notna().any():
        series_specs.append(("cadence", "Cadence"))

    return line_chart_option(
        df,
        x_col=x_col,
        y_cols=series_specs,
        title="Fréquence cardiaque, vitesse & cadence",
        x_name=x_name,
        zoom=True,
        max_points=800,
    )


def build_elevation_option(
    ts_df: pd.DataFrame,
    *,
    sport: Optional[str] = None,
    segments_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Elevation profile ECharts chart over distance (km) with unified climb/descent bands."""
    opt = base_option(
        title="Profil d'altitude segmenté",
        x_name="Distance (km)",
        y_name="Altitude (m)",
        zoom=True,
        legend=False,
    )
    if ts_df is None or ts_df.empty or "elevationM" not in ts_df.columns:
        return opt

    df = ts_df.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed", utc=True)
        df = df.sort_values("timestamp", na_position="last").reset_index(drop=True)

    dist_km = compute_cumulative_distance_km(df)
    elev = pd.to_numeric(df["elevationM"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(dist_km) & np.isfinite(elev)
    if valid.sum() < 2:
        return opt
    xv = dist_km[valid]
    yv = elev[valid]
    use_km = float(xv[-1]) > 0.0
    if not use_km:
        xv = np.arange(len(yv), dtype=float)
        opt["xAxis"]["name"] = "Points"

    # Auto-segment using unified core engine when elevation span is significant
    segs = segments_df
    if segs is None and use_km and float(np.max(yv) - np.min(yv)) >= 30.0:
        sport_norm = normalize_sport_type(sport) if sport else "TRAIL_RUN"
        seg_sport = sport_norm if sport_norm in CLIMB_SPORTS else "TRAIL_RUN"
        segs = segment_climbs_and_descents(df, sport=seg_sport)

    if len(xv) > 1000:
        idx = np.unique(np.append(np.arange(0, len(xv), max(1, len(xv) // 1000)), len(xv) - 1))
        xv, yv = xv[idx], yv[idx]

    opt["tooltip"]["trigger"] = "axis"
    opt["xAxis"]["type"] = "value"
    opt["xAxis"]["scale"] = True
    opt["yAxis"]["scale"] = True
    series: Dict[str, Any] = {
        "name": "Altitude (m)",
        "type": "line",
        "showSymbol": False,
        "lineStyle": {"width": 1.8, "color": PALETTE[2]},
        "itemStyle": {"color": PALETTE[2]},
        "data": [[round(float(x), 3), round(float(y), 1)] for x, y in zip(xv, yv)],
    }

    if isinstance(segs, pd.DataFrame) and not segs.empty:
        n_c = int((segs["segmentType"] == "climb").sum()) if "segmentType" in segs.columns else 0
        n_d = int((segs["segmentType"] == "descent").sum()) if "segmentType" in segs.columns else 0
        if n_c or n_d:
            m_lbl = f"{n_c} montée{'s' if n_c > 1 else ''}"
            d_lbl = f"{n_d} descente{'s' if n_d > 1 else ''}"
            opt["title"]["text"] = f"Profil d'altitude ({m_lbl}, {d_lbl})"
        mark_areas: list[list[Dict[str, Any]]] = []
        for _, seg in segs.iterrows():
            st_km = pd.to_numeric(seg.get("startKm"), errors="coerce")
            en_km = pd.to_numeric(seg.get("endKm"), errors="coerce")
            if pd.isna(st_km) or pd.isna(en_km):
                continue
            is_climb = str(seg.get("segmentType") or "").lower() == "climb"
            color = _CLIMB_COLOR if is_climb else _DESCENT_COLOR
            mark_areas.append(
                [
                    {
                        "xAxis": round(float(st_km), 3),
                        "itemStyle": {"color": color, "opacity": 0.16},
                        "label": {"show": False},
                    },
                    {"xAxis": round(float(en_km), 3)},
                ]
            )
        if mark_areas:
            series["markArea"] = {"silent": True, "data": mark_areas}

    opt["series"].append(series)
    return opt
