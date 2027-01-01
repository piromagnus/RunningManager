"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Garmin Integration module.
"""

from __future__ import annotations

from core.modules.contract import ModuleManifest, SlotContribution
from modules.integrations_garmin.slots import render_garmin_settings_slot

MANIFEST = ModuleManifest(
    id="integrations_garmin",
    name="Garmin Sync & Archive",
    description=(
        "Synchronisation Garmin Personal API officielle (test, 26 endpoints), "
        "API classique (garminconnect) et import archive GDPR / FIT ZIP."
    ),
    category="integration",
    icon="🔵",
    default_enabled=True,
    slots=(
        SlotContribution(
            slot="settings.integrations",
            title="Garmin Connect",
            render=render_garmin_settings_slot,
            order=20,
            module_id="integrations_garmin",
        ),
    ),
)
