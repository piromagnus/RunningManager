"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts visualizations for Race Pacing (segmented elevation & segment deltas).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from core.ui.echarts import PALETTE, bar_chart_option, base_option

_CLIMB_TYPES = {"steep_up", "run_up", "climb"}
_DESCENT_TYPES = {"down", "steep_down", "descent"}
_CLIMB_COLOR = "#F97316"
_DESCENT_COLOR = "#38BDF8"
_AID_COLOR = "#A78BFA"


def build_pacer_elevation_option(
    metrics_df: pd.DataFrame,
    segments_df: Optional[pd.DataFrame] = None,
    aid_stations_km: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Course elevation profile in ECharts with climb/descent bands & aid-station markers."""
    opt = base_option(
        title="Profil altimétrique segmenté du parcours",
        x_name="Distance (km)",
        y_name="Altitude (m)",
        zoom=True,
        legend=False,
    )
    if metrics_df is None or metrics_df.empty or "elevationM" not in metrics_df.columns:
        return opt

    x_col = "cumulated_distance" if "cumulated_distance" in metrics_df.columns else metrics_df.columns[0]
    x_vals = pd.to_numeric(metrics_df[x_col], errors="coerce")
    y_vals = pd.to_numeric(metrics_df["elevationM"], errors="coerce")
    valid = x_vals.notna() & y_vals.notna()
    if not valid.any():
        return opt
    xv = x_vals[valid].to_numpy(dtype=float)
    yv = y_vals[valid].to_numpy(dtype=float)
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
        "lineStyle": {"width": 1.8, "color": PALETTE[0]},
        "itemStyle": {"color": PALETTE[0]},
        "data": [[round(float(x), 3), round(float(y), 1)] for x, y in zip(xv, yv)],
    }

    if isinstance(segments_df, pd.DataFrame) and not segments_df.empty:
        mark_areas: list[list[Dict[str, Any]]] = []
        for _, seg in segments_df.iterrows():
            st_km = pd.to_numeric(seg.get("startKm"), errors="coerce")
            en_km = pd.to_numeric(seg.get("endKm"), errors="coerce")
            if pd.isna(st_km) or pd.isna(en_km):
                continue
            seg_type = str(seg.get("type") or seg.get("segmentType") or "").lower()
            if seg_type in _CLIMB_TYPES:
                color = _CLIMB_COLOR
            elif seg_type in _DESCENT_TYPES:
                color = _DESCENT_COLOR
            else:
                continue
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

    if aid_stations_km:
        mark_lines = [
            {
                "xAxis": round(float(a), 3),
                "label": {"show": True, "formatter": f"Ravito {float(a):.1f}k", "color": _AID_COLOR, "fontSize": 10},
            }
            for a in aid_stations_km
            if np.isfinite(float(a)) and float(a) > 0
        ]
        if mark_lines:
            series["markLine"] = {
                "silent": True,
                "symbol": "none",
                "lineStyle": {"color": _AID_COLOR, "type": "dashed", "width": 1.5},
                "data": mark_lines,
            }

    opt["series"].append(series)
    return opt


def build_pacer_deltas_option(comparison_df: pd.DataFrame) -> Dict[str, Any]:
    """Bar chart of planned vs actual time deltas per race segment."""
    if comparison_df.empty:
        return base_option(title="Deltas par segment")
    x_col = next(
        (c for c in ("segmentLabel", "segmentId", "segment", "startKm") if c in comparison_df.columns),
        comparison_df.columns[0],
    )
    y_col = next((c for c in ("deltaSec", "timeDeltaSec", "deltaMin") if c in comparison_df.columns), None)
    if y_col is None:
        return base_option(title="Deltas par segment")
    return bar_chart_option(
        comparison_df,
        x_col=x_col,
        y_cols=[(y_col, "Delta (s)")],
        title="Deltas par segment (Réalisé - Prévu)",
        y_name="s",
        colors=[PALETTE[1]],
    )
