"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Manifest for the pluggable Race Pacing module.
"""

from __future__ import annotations

from core.modules.contract import ModuleManifest, PageSpec, SlotContribution
from modules.race_pacing.page import render_race_pacing_page
from modules.race_pacing.slots import (
    render_pacing_comparison_tab_slot,
    render_replan_action_slot,
)

MANIFEST = ModuleManifest(
    id="race_pacing",
    name="Race Pacing",
    description=(
        "Planification de course GPX (trkpt/rtept), ravitaillements, "
        "replanification depuis activité et deltas segments."
    ),
    category="coaching",
    icon="⛰️",
    default_enabled=True,
    pages=(
        PageSpec(
            page_id="race_pacing",
            title="Race Pacing",
            icon="⛰️",
            render=render_race_pacing_page,
            url_path="race-pacing",
        ),
    ),
    slots=(
        SlotContribution(
            slot="activity.detail.actions",
            title="Replanifier",
            render=render_replan_action_slot,
            order=20,
            module_id="race_pacing",
        ),
        SlotContribution(
            slot="activity.detail.tabs",
            title="⛰️ Comparaison Pacing",
            render=render_pacing_comparison_tab_slot,
            order=15,
            module_id="race_pacing",
        ),
    ),
)
