"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Unified Apache ECharts option builders and Streamlit renderer for RunningManager.
All options are pure JSON-serializable dicts (fast, testable headless, zero
Altair/Matplotlib dependency).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st
from streamlit_echarts import st_echarts

from core.sports import SPORT_COLORS_MAP
from core.ui.downsampling import downsample_dataframe

PALETTE: List[str] = [
    "#F97316",  # Trail Orange (primary)
    "#38BDF8",  # Sky Blue
    "#10B981",  # Emerald
    "#A78BFA",  # Violet
    "#FB7185",  # Rose
    "#FBBF24",  # Amber
    "#14B8A6",  # Teal
    "#94A3B8",  # Slate
]

SPORT_COLORS: Dict[str, str] = dict(SPORT_COLORS_MAP)


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, int)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return round(float(v), 4) if isinstance(v, float) else int(v)
    if pd.isna(v):
        return None
    return str(v)


def _clean_list(values: Iterable[Any]) -> List[Any]:
    return [_clean_val(v) for v in values]


def base_option(
    *,
    title: Optional[str] = None,
    x_name: str = "",
    y_name: str = "",
    zoom: bool = False,
    legend: bool = True,
) -> Dict[str, Any]:
    """Return a clean, cohesive light/dark-compatible Apache ECharts base option."""
    top_pad = 66 if (title and legend) else (56 if title else (42 if legend else 28))
    opt: Dict[str, Any] = {
        "color": PALETTE,
        "backgroundColor": "transparent",
        "animationDuration": 280,
        "tooltip": {
            "trigger": "axis",
            "confine": True,
            "backgroundColor": "rgba(15, 23, 42, 0.94)",
            "borderColor": "rgba(148, 163, 184, 0.25)",
            "textStyle": {"color": "#F8FAFC", "fontSize": 12},
            "axisPointer": {"type": "cross", "label": {"backgroundColor": "#334155"}},
        },
        "grid": {
            "left": 10,
            "right": 12,
            "top": top_pad,
            "bottom": 54 if zoom else 36,
            "containLabel": True,
        },
        "xAxis": {
            "type": "category",
            "name": x_name,
            "nameLocation": "middle",
            "nameGap": 26,
            "nameTextStyle": {"color": "#64748B", "fontSize": 11},
            "axisLine": {"lineStyle": {"color": "#94A3B8"}},
            "axisLabel": {"color": "#64748B", "fontSize": 11},
            "splitLine": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "name": y_name,
            "nameGap": 12,
            "nameTextStyle": {"color": "#64748B", "fontSize": 11},
            "axisLine": {"show": False},
            "axisLabel": {"color": "#64748B", "fontSize": 11},
            "splitLine": {"lineStyle": {"color": "rgba(148, 163, 184, 0.20)"}},
        },
        "series": [],
    }
    if title:
        opt["title"] = {
            "text": title,
            "left": 8,
            "top": 2,
            "textStyle": {"color": "#475569", "fontSize": 14, "fontWeight": 600},
        }
    if legend:
        opt["legend"] = {
            "type": "scroll",
            "top": 26 if title else 4,
            "right": 12,
            "left": 12,
            "textStyle": {"color": "#64748B", "fontSize": 11},
        }
    if zoom:
        # Use slider-only dataZoom so touch/wheel vertical scrolling on mobile is never trapped.
        opt["dataZoom"] = [
            {
                "type": "slider",
                "height": 22,
                "bottom": 6,
                "brushSelect": False,
                "borderColor": "rgba(148,163,184,0.28)",
                "fillerColor": "rgba(249,115,22,0.22)",
                "textStyle": {"color": "#64748B", "fontSize": 10},
            },
        ]
    return opt


def line_chart_option(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_cols: Sequence[Tuple[str, str]],
    title: Optional[str] = None,
    x_name: str = "",
    y_name: str = "",
    area: bool = False,
    smooth: bool = False,
    zoom: bool = True,
    max_points: int = 800,
    colors: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build a multi-series ECharts line/area option with automatic LTTB downsampling."""
    if df.empty or not y_cols:
        return base_option(title=title, x_name=x_name, y_name=y_name, zoom=False)

    first_y = y_cols[0][0]
    plot_df = downsample_dataframe(df, x_col, first_y, max_points=max_points)
    opt = base_option(title=title, x_name=x_name, y_name=y_name, zoom=zoom, legend=len(y_cols) > 1)
    opt["xAxis"]["data"] = _clean_list(plot_df[x_col].tolist())

    palette = list(colors) if colors else PALETTE
    for i, (col, label) in enumerate(y_cols):
        if col not in plot_df.columns:
            continue
        color = palette[i % len(palette)]
        series: Dict[str, Any] = {
            "name": label,
            "type": "line",
            "showSymbol": len(plot_df) <= 40,
            "symbolSize": 5,
            "smooth": smooth,
            "lineStyle": {"width": 2, "color": color},
            "itemStyle": {"color": color},
            "data": _clean_list(plot_df[col].tolist()),
        }
        if area:
            series["areaStyle"] = {"opacity": 0.18, "color": color}
        opt["series"].append(series)
    return opt


def bar_chart_option(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_cols: Sequence[Tuple[str, str]],
    title: Optional[str] = None,
    x_name: str = "",
    y_name: str = "",
    stacked: bool = False,
    colors: Optional[Sequence[str]] = None,
    zoom: bool = False,
) -> Dict[str, Any]:
    """Build a grouped or stacked bar chart ECharts option."""
    opt = base_option(title=title, x_name=x_name, y_name=y_name, zoom=zoom, legend=len(y_cols) > 1)
    if df.empty:
        return opt
    opt["xAxis"]["data"] = _clean_list(df[x_col].tolist())
    palette = list(colors) if colors else PALETTE
    for i, (col, label) in enumerate(y_cols):
        if col not in df.columns:
            continue
        color = palette[i % len(palette)]
        s: Dict[str, Any] = {
            "name": label,
            "type": "bar",
            "barMaxWidth": 36,
            "itemStyle": {"color": color, "borderRadius": [3, 3, 0, 0] if not stacked else [0, 0, 0, 0]},
            "data": _clean_list(df[col].tolist()),
        }
        if stacked:
            s["stack"] = "total"
        opt["series"].append(s)
    return opt


def scatter_chart_option(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    group_col: Optional[str] = None,
    title: Optional[str] = None,
    x_name: str = "",
    y_name: str = "",
    max_points: int = 1200,
    colors: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build a numeric XY scatter chart (optionally colored by group_col)."""
    opt = base_option(title=title, x_name=x_name, y_name=y_name, zoom=True, legend=bool(group_col))
    opt["tooltip"]["trigger"] = "item"
    opt["xAxis"]["type"] = "value"
    opt["xAxis"]["scale"] = True
    opt["yAxis"]["scale"] = True
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return opt

    clean = df[[c for c in [x_col, y_col, group_col] if c and c in df.columns]].dropna(subset=[x_col, y_col])
    if len(clean) > max_points:
        clean = clean.sample(n=max_points, random_state=42)

    palette = list(colors) if colors else PALETTE
    if group_col and group_col in clean.columns:
        for i, (grp, sub) in enumerate(clean.groupby(group_col, dropna=False)):
            color = SPORT_COLORS.get(str(grp).upper(), palette[i % len(palette)])
            pts = [[_clean_val(x), _clean_val(y)] for x, y in zip(sub[x_col].tolist(), sub[y_col].tolist())]
            opt["series"].append(
                {
                    "name": str(grp),
                    "type": "scatter",
                    "symbolSize": 7,
                    "itemStyle": {"color": color, "opacity": 0.8},
                    "data": pts,
                }
            )
    else:
        pts = [[_clean_val(x), _clean_val(y)] for x, y in zip(clean[x_col].tolist(), clean[y_col].tolist())]
        opt["series"].append(
            {
                "name": y_name or y_col,
                "type": "scatter",
                "symbolSize": 7,
                "itemStyle": {"color": PALETTE[0], "opacity": 0.8},
                "data": pts,
            }
        )
    return opt


def dual_axis_chart_option(
    df: pd.DataFrame,
    *,
    x_col: str,
    left_series: Sequence[Tuple[str, str, str]],  # (col, label, "bar"|"line")
    right_series: Sequence[Tuple[str, str, str]],  # (col, label, "line"|"bar")
    title: Optional[str] = None,
    left_name: str = "",
    right_name: str = "",
    zoom: bool = True,
) -> Dict[str, Any]:
    """Build a dual-Y-axis ECharts option (e.g., load bars + ACWR/REDI/TSB line)."""
    opt = base_option(title=title, y_name=left_name, zoom=zoom, legend=True)
    opt["grid"]["top"] = 78 if title else 54
    opt["grid"]["right"] = 12
    opt["grid"]["containLabel"] = True
    opt["yAxis"] = [
        opt["yAxis"],
        {
            "type": "value",
            "name": right_name,
            "nameGap": 12,
            "nameTextStyle": {"color": "#64748B", "fontSize": 11},
            "axisLine": {"show": False},
            "axisLabel": {"color": "#64748B", "fontSize": 11},
            "splitLine": {"show": False},
        },
    ]
    if df.empty:
        return opt
    opt["xAxis"]["data"] = _clean_list(df[x_col].tolist())

    color_idx = 0
    for col, label, kind in left_series:
        if col not in df.columns:
            continue
        color = PALETTE[color_idx % len(PALETTE)]
        color_idx += 1
        opt["series"].append(
            {
                "name": label,
                "type": kind,
                "yAxisIndex": 0,
                "showSymbol": False,
                "itemStyle": {"color": color},
                "lineStyle": {"width": 2, "color": color},
                "data": _clean_list(df[col].tolist()),
            }
        )
    for col, label, kind in right_series:
        if col not in df.columns:
            continue
        color = PALETTE[color_idx % len(PALETTE)]
        color_idx += 1
        opt["series"].append(
            {
                "name": label,
                "type": kind,
                "yAxisIndex": 1,
                "showSymbol": False,
                "itemStyle": {"color": color},
                "lineStyle": {"width": 2, "color": color},
                "data": _clean_list(df[col].tolist()),
            }
        )
    return opt


def build_filtered_sports_histogram_option(
    filtered_df: pd.DataFrame,
    *,
    title: str = "Autres sports filtrés (hors sélection)",
) -> Dict[str, Any]:
    """Build a compact colored ECharts bar histogram of excluded sports (activity count)."""
    opt = base_option(title=title, y_name="Séances", zoom=False, legend=False)
    if filtered_df.empty or "label" not in filtered_df.columns or "count" not in filtered_df.columns:
        return opt
    labels = _clean_list(filtered_df["label"].tolist())
    opt["xAxis"]["data"] = labels
    opt["xAxis"]["axisLabel"]["rotate"] = 20 if len(labels) > 4 else 0
    bars = []
    for idx, row in filtered_df.reset_index(drop=True).iterrows():
        sport_code = str(row.get("sport") or "")
        color = SPORT_COLORS.get(sport_code.upper(), PALETTE[idx % len(PALETTE)])
        bars.append(
            {
                "value": int(row.get("count") or 0),
                "itemStyle": {"color": color, "borderRadius": [4, 4, 0, 0]},
            }
        )
    opt["series"].append(
        {
            "name": "Séances",
            "type": "bar",
            "barMaxWidth": 34,
            "data": bars,
            "label": {"show": True, "position": "top", "color": "#94A3B8", "fontSize": 11},
        }
    )
    return opt


def render_echarts(
    option: Dict[str, Any],
    *,
    height: int = 340,
    key: Optional[str] = None,
) -> Any:
    """Render an Apache ECharts option in Streamlit."""
    if not option.get("series"):
        st.info("Aucune donnée disponible pour ce graphique.")
        return None
    return st_echarts(options=option, height=f"{height}px", key=key)
