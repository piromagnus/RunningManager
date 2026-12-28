"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Apache ECharts visualizations for Speed Profile (max speed curves & multi-color HR/Speed clusters).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd

from core.ui.echarts import base_option, line_chart_option, scatter_chart_option

# Distinct high-contrast colors for speed profile curves & clusters (never monochrome orange)
CURVE_COLORS: List[str] = ["#38BDF8", "#10B981", "#A78BFA"]
CLUSTER_COLORS: List[str] = ["#38BDF8", "#10B981", "#FBBF24", "#A78BFA", "#FB7185", "#14B8A6", "#F97316"]


def _format_window_label(val: Any) -> str:
    try:
        sec = int(round(float(val)))
    except (TypeError, ValueError):
        return str(val)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        mins, rem = divmod(sec, 60)
        return f"{mins}m" if rem == 0 else f"{mins}m{rem:02d}"
    hrs, rem = divmod(sec, 3600)
    mins = rem // 60
    return f"{hrs}h" if mins == 0 else f"{hrs}h{mins:02d}"


def build_speed_profile_curve_option(profile_df: pd.DataFrame) -> Dict[str, Any]:
    """Maximal sustainable speed vs duration curve (Minetti speed-eq + actual speed)."""
    if profile_df.empty:
        return base_option(title="Profil de vitesse maximale")
    x_col = next(
        (c for c in ("windowSec", "durationSec", "duration", "window_sec", "distanceKm") if c in profile_df.columns),
        None,
    )
    if x_col is None:
        return base_option(title="Profil de vitesse maximale")

    y_specs: List[Tuple[str, str]] = []
    eq_col = next(
        (c for c in ("maxSpeedEqKmh", "speedEqKmh", "speed_eq_km_h") if c in profile_df.columns),
        None,
    )
    raw_col = next(
        (c for c in ("maxSpeedKmh", "speedKmh", "speed_km_h") if c in profile_df.columns),
        None,
    )
    if eq_col:
        y_specs.append((eq_col, "Vitesse éq. Minetti (km/h)"))
    if raw_col and raw_col != eq_col:
        y_specs.append((raw_col, "Vitesse réelle (km/h)"))
    if not y_specs:
        return base_option(title="Profil de vitesse maximale")

    df = profile_df.copy()
    df["_sort_x"] = pd.to_numeric(df[x_col], errors="coerce")
    df = df.sort_values("_sort_x", na_position="last").reset_index(drop=True)
    if x_col in {"windowSec", "durationSec", "duration", "window_sec"}:
        df["_x_lbl"] = df[x_col].map(_format_window_label)
        plot_x = "_x_lbl"
        x_name = "Durée"
    else:
        plot_x = x_col
        x_name = "Distance (km)"

    return line_chart_option(
        df,
        x_col=plot_x,
        y_cols=y_specs,
        title="Profil de vitesse maximale",
        x_name=x_name,
        y_name="km/h",
        area=True,
        smooth=True,
        colors=CURVE_COLORS,
    )


def build_hr_vs_speed_option(df: pd.DataFrame) -> Dict[str, Any]:
    """Multi-color scatter chart of HR vs equivalent/actual speed (colored by cluster, sport, or HR band)."""
    if df.empty:
        return base_option(title="Relation FC vs Vitesse")
    x_col = next(
        (
            c
            for c in ("speedeq_smooth", "speed_eq_km_h", "speed_km_h", "paceKmh", "speedEqKmh", "speedKmh")
            if c in df.columns
        ),
        None,
    )
    y_col = next((c for c in ("hr_shifted", "hr_smooth", "hr", "avgHr") if c in df.columns), None)
    if x_col is None or y_col is None:
        return base_option(title="Relation FC vs Vitesse")

    work = df.copy()
    grp_col: str | None = None
    colors: List[str] | None = None

    if "cluster" in work.columns:
        cl = pd.to_numeric(work["cluster"], errors="coerce")
        valid_cl = cl[cl.notna() & (cl >= 0)]
        if valid_cl.nunique() >= 2:
            work = work.loc[valid_cl.index].copy()
            work["_cluster_lbl"] = valid_cl.astype(int).map(lambda c: f"Cluster {c + 1}")
            grp_col = "_cluster_lbl"
            colors = CLUSTER_COLORS

    if grp_col is None and "sportType" in work.columns and work["sportType"].dropna().nunique() >= 2:
        grp_col = "sportType"

    if grp_col is None:
        # Fallback: color points into 5 physiological HR intensity quantiles so scatter is never monochrome
        hr_vals = pd.to_numeric(work[y_col], errors="coerce")
        valid_hr = hr_vals.dropna()
        if len(valid_hr) >= 5 and valid_hr.nunique() >= 3:
            try:
                bins = pd.qcut(valid_hr, q=min(5, valid_hr.nunique()), duplicates="drop")
                labels = [f"FC {int(iv.left)}-{int(iv.right)}" for iv in bins.cat.categories]
                work.loc[valid_hr.index, "_hr_band"] = bins.cat.rename_categories(labels).astype(str)
                grp_col = "_hr_band"
                colors = CLUSTER_COLORS
            except Exception:
                grp_col = None

    x_label = "Vitesse éq. (km/h)" if "eq" in x_col.lower() else "Vitesse (km/h)"
    return scatter_chart_option(
        work,
        x_col=x_col,
        y_col=y_col,
        group_col=grp_col,
        title="Relation FC vs Vitesse",
        x_name=x_label,
        y_name="FC (bpm)",
        colors=colors,
    )
