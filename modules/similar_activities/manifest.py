"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Similar Activities & Progression module.
"""

from __future__ import annotations

from core.events import ActivitiesImported
from core.modules.contract import EventSubscription, ModuleManifest, PageSpec, SlotContribution
from modules.similar_activities.page import render_similar_activities_page
from modules.similar_activities.slots import on_activities_imported, render_similar_activities_tab

MANIFEST = ModuleManifest(
    id="similar_activities",
    name="Similaires & Progression",
    description=(
        "Activités similaires (parcours GPS et profil distance/D+) et suivi de progression "
        "comparable (Vitesse éq., EF, Iso-FC, Pa:HR)."
    ),
    category="analysis",
    icon="🔄",
    default_enabled=True,
    depends_on=("activities",),
    pages=(
        PageSpec(
            page_id="similar_activities",
            title="Similaires",
            icon="🔄",
            render=render_similar_activities_page,
            url_path="similar",
        ),
    ),
    slots=(
        SlotContribution(
            slot="activity.detail.tabs",
            title="🔄 Similaires",
            render=render_similar_activities_tab,
            order=55,
            module_id="similar_activities",
        ),
    ),
    hooks=(EventSubscription(event_type=ActivitiesImported, handler=on_activities_imported),),
)
