"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Reusable UI primitives and Slot rendering helpers shared across all modules.
"""

from __future__ import annotations

import html
from typing import Any, Dict, Optional, Sequence, Tuple

import streamlit as st

from core.modules.contract import SlotContribution


def render_kpi_row(items: Sequence[Tuple[str, str, Optional[str]]]) -> None:
    """Render a responsive row of styled KPI cards: (label, value, optional_sub)."""
    cards = []
    for label, value, sub in items:
        sub_html = f'<div class="rm-kpi-sub">{html.escape(sub)}</div>' if sub else ""
        cards.append(
            f'<div class="rm-kpi-card">'
            f'<div class="rm-kpi-label">{html.escape(label)}</div>'
            f'<div class="rm-kpi-value">{html.escape(value)}</div>'
            f"{sub_html}</div>"
        )
    st.markdown(f'<div class="rm-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def select_athlete(api: Any, *, key: str = "global_athlete_id") -> Optional[str]:
    """Unified athlete selector persisted in session_state across pages."""
    athletes_df = api.store.read_csv("athlete.csv")
    if athletes_df.empty or "athleteId" not in athletes_df.columns:
        st.info("Aucun athlète enregistré. Créez-en un dans la page **Athlete**.")
        return None

    options: Dict[str, str] = {}
    for _, row in athletes_df.iterrows():
        aid = str(row.get("athleteId") or "").strip()
        if not aid:
            continue
        name = str(row.get("name") or "Sans nom").strip()
        options[f"{name} ({aid[:8]})"] = aid

    if not options:
        st.info("Aucun athlète valide trouvé.")
        return None

    labels = list(options.keys())
    current_id = st.session_state.get("selected_athlete_id")
    default_idx = 0
    if current_id:
        for idx, lbl in enumerate(labels):
            if options[lbl] == current_id:
                default_idx = idx
                break

    chosen_label = st.selectbox("Athlète", labels, index=default_idx, key=key)
    chosen_id = options[chosen_label]
    st.session_state["selected_athlete_id"] = chosen_id
    return chosen_id


def render_slot_tabs(
    api: Any,
    base_tabs: Sequence[Tuple[str, Any]],
    slot_name: str,
    context: Dict[str, Any],
) -> None:
    """Render lazy host + module slot tabs (only the active tab executes & mounts charts)."""
    contributions: list[SlotContribution] = api.registry.slots_for(slot_name)
    entries: list[Tuple[str, Any]] = [(title, fn) for title, fn in base_tabs] + [
        (c.title, (lambda _c=c: _c.render(api, context))) for c in contributions
    ]
    if not entries:
        return
    if len(entries) == 1:
        entries[0][1]()
        return

    labels = [title for title, _ in entries]
    tab_key = f"_lazy_tab_{slot_name.replace('.', '_')}"
    selected = st.segmented_control(
        "Section",
        options=labels,
        default=labels[0],
        selection_mode="single",
        key=tab_key,
        label_visibility="collapsed",
    )
    active_label = selected if selected in labels else labels[0]
    for title, render_fn in entries:
        if title == active_label:
            render_fn()
            break


def render_slot_sections(
    api: Any,
    slot_name: str,
    context: Dict[str, Any],
) -> None:
    """Render active module contributions sequentially as sections."""
    for contrib in api.registry.slots_for(slot_name):
        st.markdown(f"### {contrib.title}")
        contrib.render(api, context)
