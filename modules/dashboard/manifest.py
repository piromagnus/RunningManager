"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Dashboard module.
"""

from __future__ import annotations

from core.modules.contract import ModuleManifest, PageSpec
from modules.dashboard.page import render_dashboard_page

MANIFEST = ModuleManifest(
    id="dashboard",
    name="Dashboard",
    description="Charge d'entraînement (aigu/chronique), PMC (CTL/ATL/TSB), REDI et onglets des modules analytiques.",
    category="core_view",
    icon="📊",
    default_enabled=True,
    pages=(
        PageSpec(
            page_id="dashboard",
            title="Dashboard",
            icon="📊",
            render=render_dashboard_page,
            url_path="dashboard",
        ),
    ),
)
