"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Analytics module.
"""

from __future__ import annotations

from core.modules.contract import ModuleManifest, PageSpec
from modules.analytics.page import render_analytics_page

MANIFEST = ModuleManifest(
    id="analytics",
    name="Analytics",
    description="Comparaison Prévu vs Réalisé (semaine/jour), répartition empilée par type de sport et slots zones HR.",
    category="core_view",
    icon="📈",
    default_enabled=True,
    pages=(
        PageSpec(
            page_id="analytics",
            title="Analytics",
            icon="📈",
            render=render_analytics_page,
            url_path="analytics",
        ),
    ),
)
