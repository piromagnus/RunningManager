"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts option builders for the Similar Activities module: longitudinal
progression line+scatter with current-activity highlight and dashed Theil-Sen
trendline, speed-vs-HR shift scatter (aerobic progression = up-left shift), and
Pa:HR decoupling bars with durability color coding. All options are pure
JSON-safe dicts (allow_nan=False), tooltip-confined, slider-only dataZoom.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from core.ui.echarts import base_option

TRAIL_ORANGE = "#F97316"
SKY_BLUE = "#38BDF8"
EMERALD = "#10B981"
AMBER = "#FBBF24"
ROSE = "#FB7185"
SLATE = "#94A3B8"

_DECOUPLING_GOOD = 5.0
_DECOUPLING_OK = 10.0


def _clean(value: Any) -> Any:
    """Convert a scalar to a JSON-safe value (NaN/inf -> None, numpy -> native)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        parsed = float(value)
        return round(parsed, 4) if math.isfinite(parsed) else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _prepare_series_df(matched_df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    """Return a date-sorted frame with ``_date`` and ``_metric`` columns."""
    if matched_df.empty or metric_col not in matched_df.columns:
        return pd.DataFrame()
    df = matched_df.copy()
    date_col = next((c for c in ("startTime", "startDate", "date") if c in df.columns), None)
    if date_col is None:
        return pd.DataFrame()
    df["_date"] = pd.to_datetime(df[date_col], errors="coerce", format="mixed", utc=True)
    df["_metric"] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df[df["_date"].notna() & df["_metric"].notna()].sort_values("_date")
    return df.reset_index(drop=True)


def build_progression_chart_option(
    matched_df: pd.DataFrame,
    current_id: Optional[str],
    metric_col: str,
    metric_label: str,
    trend: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Chronological progression line+scatter; current activity in Trail Orange.

    Adds a dashed trendline when ``trend["significant"]`` is True.
    """
    opt = base_option(
        title=f"Progression — {metric_label}",
        x_name="Date",
        y_name=metric_label,
        zoom=True,
        legend=True,
    )
    df = _prepare_series_df(matched_df, metric_col)
    if df.empty:
        return opt
    labels = [d.strftime("%d/%m/%y") for d in df["_date"]]
    values = [_clean(v) for v in df["_metric"].tolist()]
    opt["xAxis"]["data"] = labels
    opt["series"].append(
        {
            "name": metric_label,
            "type": "line",
            "showSymbol": True,
            "symbolSize": 6,
            "connectNulls": False,
            "lineStyle": {"width": 2, "color": SKY_BLUE},
            "itemStyle": {"color": SKY_BLUE},
            "data": values,
        }
    )
    if current_id and "activityId" in df.columns:
        is_current = (df["activityId"].astype(str) == str(current_id)).tolist()
        if any(is_current):
            cur_data = [
                {"value": v, "itemStyle": {"color": TRAIL_ORANGE}} if flag else None
                for v, flag in zip(values, is_current)
            ]
            opt["series"].append(
                {
                    "name": "Séance actuelle",
                    "type": "scatter",
                    "symbolSize": 13,
                    "itemStyle": {"color": TRAIL_ORANGE, "borderColor": "#FFFFFF", "borderWidth": 1},
                    "z": 10,
                    "data": cur_data,
                }
            )
    if trend and trend.get("significant") and len(trend.get("trend_y") or []) == 2 and len(labels) >= 2:
        y0 = _clean(trend["trend_y"][0])
        y1 = _clean(trend["trend_y"][1])
        if y0 is not None and y1 is not None:
            opt["series"][0]["markLine"] = {
                "silent": True,
                "symbol": "none",
                "animation": False,
                "lineStyle": {"type": "dashed", "color": TRAIL_ORANGE, "width": 2},
                "label": {"show": False},
                "data": [[{"coord": [labels[0], y0]}, {"coord": [labels[-1], y1]}]],
            }
    return opt


def build_speed_vs_hr_shift_option(
    matched_df: pd.DataFrame,
    current_id: Optional[str],
) -> Dict[str, Any]:
    """Scatter of avgHr (X) vs gapSpeedKmh (Y) in chronological buckets.

    Aerobic progression shows as an up-left shift (faster at lower HR):
    Ancien (slate) -> Intermédiaire (sky) -> Récent (emerald), current in orange.
    """
    opt = base_option(
        title="Vitesse éq. vs FC — décalage aérobie",
        x_name="FC moyenne (bpm)",
        y_name="Vitesse éq. (km/h)",
        zoom=True,
        legend=True,
    )
    opt["tooltip"]["trigger"] = "item"
    opt["xAxis"]["type"] = "value"
    opt["xAxis"]["scale"] = True
    opt["yAxis"]["scale"] = True
    if matched_df.empty or not {"avgHr", "gapSpeedKmh"}.issubset(matched_df.columns):
        return opt
    df = matched_df.copy()
    date_col = next((c for c in ("startTime", "startDate", "date") if c in df.columns), None)
    if date_col is not None:
        df["_date"] = pd.to_datetime(df[date_col], errors="coerce", format="mixed", utc=True)
        df = df.sort_values("_date")
    df["_hr"] = pd.to_numeric(df["avgHr"], errors="coerce")
    df["_spd"] = pd.to_numeric(df["gapSpeedKmh"], errors="coerce")
    df = df[df["_hr"].notna() & df["_spd"].notna()].reset_index(drop=True)
    if df.empty:
        return opt

    is_current = (
        (df["activityId"].astype(str) == str(current_id)).to_numpy()
        if current_id and "activityId" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    bucket_labels = ["Ancien", "Intermédiaire", "Récent"]
    bucket_colors = [SLATE, SKY_BLUE, EMERALD]
    # Chronological thirds over non-current rows.
    hist_idx = np.flatnonzero(~is_current)
    splits = np.array_split(hist_idx, 3) if hist_idx.size else []
    for label, color, idxs in zip(bucket_labels, bucket_colors, splits):
        if len(idxs) == 0:
            continue
        pts = [[_clean(df["_hr"].iloc[i]), _clean(df["_spd"].iloc[i])] for i in idxs]
        opt["series"].append(
            {
                "name": label,
                "type": "scatter",
                "symbolSize": 9,
                "itemStyle": {"color": color, "opacity": 0.85},
                "data": pts,
            }
        )
    if is_current.any():
        pts = [
            [_clean(df["_hr"].iloc[i]), _clean(df["_spd"].iloc[i])]
            for i in np.flatnonzero(is_current)
        ]
        opt["series"].append(
            {
                "name": "Séance actuelle",
                "type": "scatter",
                "symbolSize": 14,
                "itemStyle": {"color": TRAIL_ORANGE, "borderColor": "#FFFFFF", "borderWidth": 1},
                "z": 10,
                "data": pts,
            }
        )
    return opt


def build_decoupling_bar_option(
    matched_df: pd.DataFrame,
    current_id: Optional[str],
) -> Dict[str, Any]:
    """Bar chart of Pa:HR (%) across matched long outings.

    Color coding: < 5% emerald (durable), 5-10% amber, > 10% rose (drift).
    """
    opt = base_option(
        title="Découplage Pa:HR (%) — sorties longues",
        x_name="Date",
        y_name="Pa:HR (%)",
        zoom=False,
        legend=False,
    )
    df = _prepare_series_df(matched_df, "paHrPct")
    if df.empty:
        return opt
    labels = [d.strftime("%d/%m/%y") for d in df["_date"]]
    opt["xAxis"]["data"] = labels
    is_current = (
        (df["activityId"].astype(str) == str(current_id)).tolist()
        if current_id and "activityId" in df.columns
        else [False] * len(df)
    )
    bars = []
    for value, flag in zip(df["_metric"].tolist(), is_current):
        v = float(value)
        color = EMERALD if v < _DECOUPLING_GOOD else (AMBER if v <= _DECOUPLING_OK else ROSE)
        item_style: Dict[str, Any] = {"color": color, "borderRadius": [3, 3, 0, 0]}
        if flag:
            item_style["borderColor"] = TRAIL_ORANGE
            item_style["borderWidth"] = 2
        bars.append({"value": round(v, 2), "itemStyle": item_style})
    opt["series"].append(
        {
            "name": "Pa:HR (%)",
            "type": "bar",
            "barMaxWidth": 34,
            "data": bars,
            "markLine": {
                "silent": True,
                "symbol": "none",
                "animation": False,
                "label": {"show": True, "color": "#64748B", "fontSize": 10},
                "data": [
                    {"yAxis": _DECOUPLING_GOOD, "lineStyle": {"type": "dashed", "color": AMBER, "width": 1}},
                    {"yAxis": _DECOUPLING_OK, "lineStyle": {"type": "dashed", "color": ROSE, "width": 1}},
                ],
            },
        }
    )
    return opt
