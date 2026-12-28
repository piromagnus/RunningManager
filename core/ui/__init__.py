"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core UI & Apache ECharts visualization kit.
"""

from __future__ import annotations

from core.ui.components import (
    render_back_button,
    render_kpi_row,
    render_mobile_nav,
    render_slot_sections,
    render_slot_tabs,
    select_athlete,
)
from core.ui.downsampling import downsample_dataframe, lttb_indices, lttb_xy
from core.ui.echarts import (
    PALETTE,
    SPORT_COLORS,
    bar_chart_option,
    base_option,
    dual_axis_chart_option,
    line_chart_option,
    render_echarts,
    scatter_chart_option,
)
from core.ui.theme import apply_theme

__all__ = [
    "PALETTE",
    "SPORT_COLORS",
    "apply_theme",
    "bar_chart_option",
    "base_option",
    "downsample_dataframe",
    "dual_axis_chart_option",
    "line_chart_option",
    "lttb_indices",
    "lttb_xy",
    "render_back_button",
    "render_echarts",
    "render_kpi_row",
    "render_mobile_nav",
    "render_slot_sections",
    "render_slot_tabs",
    "scatter_chart_option",
    "select_athlete",
]
