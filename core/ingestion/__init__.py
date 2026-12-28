"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Shared activity track parsing (FIT/GPX/TCX/GZ), merge-safe helpers, and
cross-provider deduplication (Garmin <-> Strava).
"""

from __future__ import annotations

from core.ingestion.dedup import (
    ActivityMatchIndex,
    canonical_sport_family,
    find_duplicate_pairs,
)
from core.ingestion.merge import (
    apply_row_updates_inplace,
    is_empty_value,
    merge_activity_row_updates,
    merge_fill_empty,
    raw_needs_enrichment,
)
from core.ingestion.metadata import (
    ActivityMetadataService,
    PendingMetadataProposal,
)
from core.ingestion.track_parser import TIMESERIES_COLUMNS, parse_strava_track_file

parse_activity_track_file = parse_strava_track_file

__all__ = [
    "ActivityMatchIndex",
    "ActivityMetadataService",
    "PendingMetadataProposal",
    "TIMESERIES_COLUMNS",
    "apply_row_updates_inplace",
    "canonical_sport_family",
    "find_duplicate_pairs",
    "is_empty_value",
    "merge_activity_row_updates",
    "merge_fill_empty",
    "parse_activity_track_file",
    "parse_strava_track_file",
    "raw_needs_enrichment",
]
