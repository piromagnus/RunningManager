"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Planner & Coaching module.
"""

from __future__ import annotations

from core.modules.contract import ModuleManifest, PageSpec, SlotContribution
from modules.planner.page import render_planner_page
from modules.planner.slots import (
    render_activity_intervals_tab_slot,
    render_activity_link_action_slot,
    render_unlinked_sessions_slot,
)
from modules.planner.subpages import render_session_creator_page, render_session_detail_page

MANIFEST = ModuleManifest(
    id="planner",
    name="Planner & Coaching",
    description=(
        "Calendrier hebdo, séances planifiées, éditeur d'intervalles, modèles, "
        "association RPE et comparaison intervalles."
    ),
    category="coaching",
    icon="📅",
    default_enabled=True,
    pages=(
        PageSpec(
            page_id="planner",
            title="Planner",
            icon="📅",
            render=render_planner_page,
            url_path="planner",
        ),
        PageSpec(
            page_id="session_detail",
            title="Session",
            icon="📝",
            render=render_session_detail_page,
            url_path="session",
        ),
        PageSpec(
            page_id="session_creator",
            title="Session Creator",
            icon="🧱",
            render=render_session_creator_page,
            url_path="session-creator",
        ),
    ),
    slots=(
        SlotContribution(
            slot="activities.footer",
            title="Séances planifiées non liées",
            render=render_unlinked_sessions_slot,
            order=10,
            module_id="planner",
        ),
        SlotContribution(
            slot="activity.detail.actions",
            title="Associer séance",
            render=render_activity_link_action_slot,
            order=10,
            module_id="planner",
        ),
        SlotContribution(
            slot="activity.detail.tabs",
            title="⏱️ Intervalles",
            render=render_activity_intervals_tab_slot,
            order=20,
            module_id="planner",
        ),
    ),
)
