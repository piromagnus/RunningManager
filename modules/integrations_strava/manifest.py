"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Strava Integration module.
"""

from __future__ import annotations

from core.modules.contract import ModuleManifest, SlotContribution
from modules.integrations_strava.slots import render_strava_settings_slot

MANIFEST = ModuleManifest(
    id="integrations_strava",
    name="Strava Sync & Archive",
    description="Synchronisation OAuth Strava API, reconstruction cache et import archive GDPR ZIP.",
    category="integration",
    icon="🟠",
    default_enabled=True,
    slots=(
        SlotContribution(
            slot="settings.integrations",
            title="Strava",
            render=render_strava_settings_slot,
            order=10,
            module_id="integrations_strava",
        ),
    ),
)
