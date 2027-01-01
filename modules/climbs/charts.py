"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts option builders for the Climbs & Descents module.
All options are pure JSON-serializable dicts (json.dumps allow_nan=False safe),
tooltip.confine=True, grid.containLabel=True, slider-only dataZoom.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import pandas as pd

from core.sports import sport_label
from core.ui.echarts import PALETTE, base_option
from modules.climbs.segmentation import format_anomaly_reasons

CLIMB_COLOR = "#F97316"  # Orange
DESCENT_COLOR = "#38BDF8"  # Sky blue
VALID_COLOR = "#10B981"  # Emerald
EXCLUDED_COLOR = "#94A3B8"  # Slate
ANOMALY_COLOR = "#FB7185"  # Rose
VMA_REF_COLOR = "#A78BFA"  # Violet


def _clean(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, 4)
    if isinstance(v, (int, bool)):
        return v
    if pd.isna(v):
        return None
    return str(v)


def build_segmented_elevation_option(
    ts_df: pd.DataFrame,
    segments_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Elevation line chart with colored markArea overlays for climbs/descents.

    Climbs shown in orange, descents in sky blue. Uses slider-only dataZoom.
    """
    opt = base_option(
        title="Profil altimétrique segmenté",
        x_name="Distance (km)",
        y_name="Altitude (m)",
        zoom=True,
        legend=True,
    )
    opt["tooltip"]["trigger"] = "axis"

    if ts_df is None or ts_df.empty or "elevationM" not in ts_df.columns:
        return opt

    df = ts_df.copy()
    # Build cumulative distance if not present
    if "cumDistKm" not in df.columns:
        if "lat" in df.columns and "lon" in df.columns:
            from modules.climbs.segmentation import _compute_step_distances_m

            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed", utc=True)
                df = df.sort_values("timestamp").reset_index(drop=True)
                dt_sec = df["timestamp"].diff().dt.total_seconds().to_numpy(dtype=float)
                dt_sec = np_clip_dt(dt_sec)
            else:
                dt_sec = [1.0] * len(df)
            step_m = _compute_step_distances_m(df, dt_sec)
            df["cumDistKm"] = pd.Series(step_m).cumsum() / 1000.0
        elif "paceKmh" in df.columns and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed", utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)
            dt_sec = df["timestamp"].diff().dt.total_seconds().fillna(0.0).clip(0.0, 300.0)
            pace = pd.to_numeric(df["paceKmh"], errors="coerce").fillna(0.0)
            df["cumDistKm"] = (pace / 3600.0 * dt_sec).cumsum()
        else:
            df["cumDistKm"] = range(len(df))

    elev = pd.to_numeric(df["elevationM"], errors="coerce")
    dist = pd.to_numeric(df["cumDistKm"], errors="coerce")
    valid = elev.notna() & dist.notna()
    df = df[valid].copy()
    if df.empty:
        return opt

    # Downsample for performance
    max_points = 1500
    if len(df) > max_points:
        step = max(1, len(df) // max_points)
        df = df.iloc[::step].reset_index(drop=True)

    opt["xAxis"]["type"] = "value"
    opt["xAxis"]["scale"] = True
    opt["series"].append(
        {
            "name": "Altitude",
            "type": "line",
            "showSymbol": False,
            "lineStyle": {"width": 1.5, "color": "#64748B"},
            "itemStyle": {"color": "#64748B"},
            "data": [[_clean(d), _clean(e)] for d, e in zip(df["cumDistKm"], df["elevationM"])],
        }
    )

    # markArea overlays for each segment
    if segments_df is not None and not segments_df.empty:
        mark_areas: list[Dict[str, Any]] = []
        for _, seg in segments_df.iterrows():
            st_km = _clean(seg.get("startKm"))
            en_km = _clean(seg.get("endKm"))
            if st_km is None or en_km is None:
                continue
            is_climb = seg.get("segmentType") == "climb"
            color = CLIMB_COLOR if is_climb else DESCENT_COLOR
            mark_areas.append(
                [
                    {
                        "xAxis": st_km,
                        "itemStyle": {"color": color, "opacity": 0.12},
                        "label": {"show": False},
                    },
                    {"xAxis": en_km},
                ]
            )
        if mark_areas:
            opt["series"][0]["markArea"] = {
                "silent": True,
                "itemStyle": {"opacity": 0.12},
                "data": mark_areas,
            }

    return opt


def np_clip_dt(dt_sec: Any) -> Any:
    """Clip dt values to [0, 300] and fill non-positive with median."""
    import numpy as np

    arr = np.asarray(dt_sec, dtype=float)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.clip(arr, 0.0, 300.0)
    pos = arr[arr > 0]
    fill = float(np.median(pos)) if len(pos) else 1.0
    arr = np.where(arr <= 0, fill, arr)
    if len(arr):
        arr[0] = 0.0
    return arr


def build_vam_ranking_option(
    ranking_df: pd.DataFrame,
    *,
    metric_col: str,
    title: str,
    y_name: str,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Top-N horizontal bar chart of ranked segments by the chosen metric."""
    if ranking_df is None or ranking_df.empty or metric_col not in ranking_df.columns:
        return base_option(title=title, y_name=y_name, zoom=False, legend=False)

    df = ranking_df.copy()
    df["_metric"] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df[df["_metric"].notna()].head(top_n)
    if df.empty:
        return base_option(title=title, y_name=y_name, zoom=False, legend=False)

    # Build label + rich hover text for each bar
    labels: list[str] = []
    bar_items: list[Dict[str, Any]] = []
    for _, row in df.iterrows():
        rank = int(row.get("rank", 0)) if pd.notna(row.get("rank")) else 0
        raw_name = str(row.get("name") or row.get("activityId") or "")
        name = raw_name[:26]
        seg_id = int(row.get("segmentId", 0)) if pd.notna(row.get("segmentId")) else 0
        date_str = str(row.get("startTime") or "")[:10]
        is_climb = row.get("segmentType") == "climb"
        gain = row.get("elevGainM") if is_climb else row.get("elevLossM")
        try:
            gain_str = f"{int(round(float(gain)))} m"
        except (ValueError, TypeError):
            gain_str = ""
        try:
            grade_str = f"{float(row.get('avgGrade', 0.0)) * 100.0:.1f}%"
        except (ValueError, TypeError):
            grade_str = ""
        is_excl = bool(row.get("isExcluded", False))
        is_anom = bool(row.get("isAnomaly", False))
        reason_txt = format_anomaly_reasons(row.get("anomalyReasons")) if is_anom else ""
        prefix = "⚠️ " if is_anom and not is_excl else ("🚫 " if is_excl else "")
        labels.append(f"#{rank} {prefix}{name} {gain_str}".strip())
        if is_excl:
            color = EXCLUDED_COLOR
        elif is_anom:
            color = ANOMALY_COLOR
        else:
            color = CLIMB_COLOR if is_climb else DESCENT_COLOR
        val = _clean(row["_metric"])
        tip_parts = [f"<b>#{rank} {raw_name[:42]}</b>" + (f" ({date_str})" if date_str else "")]
        tip_parts.append(f"Segment #{seg_id} · {gain_str} · pente {grade_str}")
        tip_parts.append(f"{y_name} : <b>{val}</b>")
        if is_excl:
            tip_parts.append("🚫 Exclu manuellement")
        elif is_anom:
            tip_parts.append(f"⚠️ Alerte auto : {reason_txt or 'à vérifier'}")
        bar_items.append(
            {
                "name": "<br/>".join(tip_parts),
                "value": val,
                "itemStyle": {"color": color},
            }
        )

    opt = base_option(title=title, x_name="", y_name=y_name, zoom=False, legend=False)
    opt["tooltip"]["trigger"] = "item"
    opt["tooltip"]["formatter"] = "{b}"
    opt["xAxis"]["type"] = "value"
    opt["yAxis"]["type"] = "category"
    opt["yAxis"]["data"] = labels[::-1]  # Reverse for top-at-top display
    opt["yAxis"]["axisLabel"] = {"color": "#64748B", "fontSize": 10, "width": 195, "overflow": "truncate"}
    opt["series"].append(
        {
            "name": y_name,
            "type": "bar",
            "barMaxWidth": 24,
            "itemStyle": {"borderRadius": [0, 3, 3, 0]},
            "label": {"show": True, "position": "right", "color": "#94A3B8", "fontSize": 10},
            "data": bar_items[::-1],
        }
    )
    opt["grid"]["left"] = 10
    opt["grid"]["containLabel"] = True
    return opt


def build_vma_envelope_option(
    climbs_df: pd.DataFrame,
    vma_summary: Dict[str, Any],
    *,
    sport: str,
) -> Dict[str, Any]:
    """Scatter of durationMin vs vamMovMh colored by validity + VMA reference line."""
    opt = base_option(
        title=f"Enveloppe VMA montée — {sport}",
        x_name="Durée (min)",
        y_name="VAM (m+/h)",
        zoom=True,
        legend=True,
    )
    opt["tooltip"]["trigger"] = "item"
    opt["tooltip"]["formatter"] = "{b}"
    opt["xAxis"]["type"] = "value"
    opt["xAxis"]["scale"] = True
    opt["yAxis"]["scale"] = True

    if climbs_df is None or climbs_df.empty:
        return opt

    df = climbs_df.copy()
    if "segmentType" in df.columns:
        df = df[df["segmentType"] == "climb"]
    if df.empty:
        return opt

    df["_dur"] = pd.to_numeric(df.get("movingSec"), errors="coerce") / 60.0
    df["_vam"] = pd.to_numeric(df.get("vamMovMh"), errors="coerce")
    df = df[df["_dur"].notna() & df["_vam"].notna() & (df["_vam"] > 0)]
    if df.empty:
        return opt

    # Classify points: normal / auto-alert / manually excluded
    def _classify(row: Any) -> str:
        if bool(row.get("isExcluded", False)):
            return "Exclu manuel"
        if bool(row.get("isAnomaly", False)):
            return "Alerte auto"
        return "Normal"

    df["_class"] = df.apply(_classify, axis=1)
    class_colors = {"Normal": VALID_COLOR, "Alerte auto": ANOMALY_COLOR, "Exclu manuel": EXCLUDED_COLOR}

    for cls in ("Normal", "Alerte auto", "Exclu manuel"):
        sub = df[df["_class"] == cls]
        if sub.empty:
            continue
        pts = []
        for _, row in sub.iterrows():
            dur_val = _clean(row["_dur"])
            vam_val = _clean(row["_vam"])
            raw_name = str(row.get("name") or row.get("activityId") or "Activité")[:42]
            date_str = str(row.get("startTime") or "")[:10]
            seg_id = int(row.get("segmentId", 0)) if pd.notna(row.get("segmentId")) else 0
            sp_lbl = sport_label(str(row.get("sport") or "")) if row.get("sport") else ""
            gain_v = pd.to_numeric(row.get("elevGainM"), errors="coerce")
            grade_v = pd.to_numeric(row.get("avgGrade"), errors="coerce")
            hrr_v = pd.to_numeric(row.get("meanHrr"), errors="coerce")
            parts = [f"<b>{raw_name}</b>" + (f" ({date_str})" if date_str else "")]
            meta = f"Seg #{seg_id}" + (f" · {sp_lbl}" if sp_lbl else "")
            if pd.notna(gain_v):
                meta += f" · D+ {gain_v:.0f} m"
            if pd.notna(grade_v):
                meta += f" · {grade_v * 100.0:.1f}%"
            parts.append(meta)
            perf = f"Durée {float(row['_dur']):.1f} min · VAM <b>{float(row['_vam']):.0f} m+/h</b>"
            if pd.notna(hrr_v):
                perf += f" · {hrr_v * 100.0:.0f}% HRR"
            parts.append(perf)
            if cls == "Exclu manuel":
                parts.append("🚫 Exclu manuellement")
            elif cls == "Alerte auto":
                reason_txt = format_anomaly_reasons(row.get("anomalyReasons"))
                parts.append(f"⚠️ Alerte auto : {reason_txt or 'à vérifier'}")
            pts.append({"name": "<br/>".join(parts), "value": [dur_val, vam_val]})
        opt["series"].append(
            {
                "name": cls,
                "type": "scatter",
                "symbolSize": 9 if cls == "Alerte auto" else 8,
                "itemStyle": {"color": class_colors.get(cls, PALETTE[0]), "opacity": 0.82},
                "data": pts,
            }
        )

    # VMA reference line
    vma_mh = vma_summary.get("vma_mh")
    if vma_mh is not None and isinstance(vma_mh, (int, float)) and math.isfinite(float(vma_mh)):
        opt["series"].append(
            {
                "name": f"VMA estimée ({float(vma_mh):.0f} m+/h)",
                "type": "line",
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "lineStyle": {"color": VMA_REF_COLOR, "type": "dashed", "width": 2},
                    "label": {
                        "show": True,
                        "position": "end",
                        "formatter": f"VMA {float(vma_mh):.0f} m+/h",
                        "color": VMA_REF_COLOR,
                        "fontSize": 11,
                    },
                    "data": [{"yAxis": float(vma_mh)}],
                },
                "data": [],
            }
        )

    return opt
