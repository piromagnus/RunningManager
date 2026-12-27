"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Activities module (feed + detail + GPX export).
"""

from __future__ import annotations

from core.modules.contract import ModuleManifest, PageSpec
from modules.activities.detail_page import render_activity_detail_page
from modules.activities.page import render_activities_page

MANIFEST = ModuleManifest(
    id="activities",
    name="Activities",
    description=(
        "Flux d'activités DuckDB (< 20 ms), filtres avancés, détail timeseries ECharts, "
        "carte GPS et export GPX."
    ),
    category="core_view",
    icon="🏃",
    default_enabled=True,
    pages=(
        PageSpec(
            page_id="activities",
            title="Activities",
            icon="🏃",
            render=render_activities_page,
            url_path="activities",
        ),
        PageSpec(
            page_id="activity_detail",
            title="Activity",
            icon="📍",
            render=render_activity_detail_page,
            url_path="activity",
        ),
    ),
)
