"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Climbs & Descents module.
"""

from __future__ import annotations

from core.events import ActivitiesImported, MetricsRecomputed
from core.modules.contract import EventSubscription, ModuleManifest, PageSpec, SlotContribution
from modules.climbs.page import render_climbs_page
from modules.climbs.slots import (
    on_activities_imported,
    on_metrics_recomputed,
    render_activity_climbs_tab,
)

MANIFEST = ModuleManifest(
    id="climbs",
    name="Montées & Descentes",
    description=(
        "Segmentation montées/descentes (ski de rando, trail, rando, vélo), "
        "m+/h, m-/h, VMA montée et classement avec exclusions."
    ),
    category="analysis",
    icon="🧗",
    default_enabled=True,
    depends_on=("activities",),
    pages=(
        PageSpec(
            page_id="climbs",
            title="Montées",
            icon="🧗",
            render=render_climbs_page,
            url_path="climbs",
        ),
    ),
    slots=(
        SlotContribution(
            slot="activity.detail.tabs",
            title="🧗 Montées & Descentes",
            render=render_activity_climbs_tab,
            order=45,
            module_id="climbs",
        ),
    ),
    hooks=(
        EventSubscription(event_type=ActivitiesImported, handler=on_activities_imported),
        EventSubscription(event_type=MetricsRecomputed, handler=on_metrics_recomputed),
    ),
)
