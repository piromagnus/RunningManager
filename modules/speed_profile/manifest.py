"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Speed Profile & HR-Speed analysis module.
"""

from __future__ import annotations

from core.events import MetricsRecomputed
from core.modules.contract import EventSubscription, ModuleManifest, SlotContribution
from modules.speed_profile.slots import (
    on_metrics_recomputed,
    render_activity_speed_profile_tab,
    render_dashboard_speed_profile_tab,
)

MANIFEST = ModuleManifest(
    id="speed_profile",
    name="Speed Profile & FC",
    description="Profils de vitesse max (Minetti), clusters FC/vitesse et enveloppe d'endurance HRR vs durée.",
    category="analysis",
    icon="⚡",
    default_enabled=True,
    slots=(
        SlotContribution(
            slot="activity.detail.tabs",
            title="⚡ Profil Vitesse",
            render=render_activity_speed_profile_tab,
            order=40,
            module_id="speed_profile",
        ),
        SlotContribution(
            slot="dashboard.tabs",
            title="⚡ Vitesse & Endurance HRR",
            render=render_dashboard_speed_profile_tab,
            order=20,
            module_id="speed_profile",
        ),
    ),
    hooks=(EventSubscription(event_type=MetricsRecomputed, handler=on_metrics_recomputed),),
)
