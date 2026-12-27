"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable HR Zones (GMM) analysis module.
"""

from __future__ import annotations

from core.events import MetricsRecomputed
from core.modules.contract import EventSubscription, ModuleManifest, SlotContribution
from modules.hr_zones.slots import (
    on_metrics_recomputed,
    render_activity_hr_zones_tab,
    render_analytics_hr_zones_section,
    render_dashboard_hr_zones_tab,
)

MANIFEST = ModuleManifest(
    id="hr_zones",
    name="HR Zones (GMM)",
    description="Détection GMM des zones cardiaques, évolution des frontières et temps passé par zone.",
    category="analysis",
    icon="❤️",
    default_enabled=True,
    slots=(
        SlotContribution(
            slot="activity.detail.tabs",
            title="❤️ Zones HR",
            render=render_activity_hr_zones_tab,
            order=30,
            module_id="hr_zones",
        ),
        SlotContribution(
            slot="dashboard.tabs",
            title="❤️ Zones HR",
            render=render_dashboard_hr_zones_tab,
            order=30,
            module_id="hr_zones",
        ),
        SlotContribution(
            slot="analytics.sections",
            title="Temps passé dans chaque zone HR",
            render=render_analytics_hr_zones_section,
            order=20,
            module_id="hr_zones",
        ),
    ),
    hooks=(EventSubscription(event_type=MetricsRecomputed, handler=on_metrics_recomputed),),
)
