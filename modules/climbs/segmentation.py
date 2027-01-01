"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Re-exports the canonical activity-adaptive climb/descent segmentation and
uphill VMA engine from ``core.metrics.climb_segmentation``.
"""

from __future__ import annotations

from core.metrics.climb_segmentation import (
    ANOMALY_REASON_LABELS,
    ASC_FACTOR_BY_SPORT,
    CLIMB_SPORTS,
    SEGMENT_COLUMNS,
    SPORT_CLIMB_PARAMS,
    VMA_GROUP_LABELS,
    VMA_GROUPS,
    _compute_step_distances_m,
    _distance_to_orig_bounds,
    _empty_segments,
    _filter_barometric_spikes,
    _haversine_m,
    _merge_same_sign_spans,
    _merge_symmetric_spans,
    _plausible_vam_range,
    _resample_to_distance_grid,
    _resolve_adaptive_granularity,
    _trim_macro_segment_bounds,
    compute_cumulative_distance_km,
    estimate_uphill_vma,
    format_anomaly_reasons,
    partition_route_segments,
    segment_climbs_and_descents,
    smooth_elevation,
    vma_group_for_sport,
    vma_group_label,
    vma_group_sports,
)

__all__ = [
    "ANOMALY_REASON_LABELS",
    "ASC_FACTOR_BY_SPORT",
    "CLIMB_SPORTS",
    "SEGMENT_COLUMNS",
    "SPORT_CLIMB_PARAMS",
    "VMA_GROUPS",
    "VMA_GROUP_LABELS",
    "_compute_step_distances_m",
    "_distance_to_orig_bounds",
    "_empty_segments",
    "_filter_barometric_spikes",
    "_haversine_m",
    "_merge_same_sign_spans",
    "_merge_symmetric_spans",
    "_plausible_vam_range",
    "_resample_to_distance_grid",
    "_resolve_adaptive_granularity",
    "_trim_macro_segment_bounds",
    "compute_cumulative_distance_km",
    "estimate_uphill_vma",
    "format_anomaly_reasons",
    "partition_route_segments",
    "segment_climbs_and_descents",
    "smooth_elevation",
    "vma_group_for_sport",
    "vma_group_label",
    "vma_group_sports",
]
