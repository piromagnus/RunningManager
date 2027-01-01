"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Reusable UI primitives and Slot rendering helpers shared across all modules.
"""

from __future__ import annotations

import html
import re
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import streamlit as st

from core.modules.contract import SlotContribution
from core.sports import (
    load_configured_default_sports,
    sort_sport_codes,
    sport_label,
)


def _telemetry() -> Optional[Any]:
    api = st.session_state.get("core_api")
    return getattr(api, "telemetry", None) if api is not None else None


def _base_tab_meta(slot_name: str, title: str) -> Tuple[str, str]:
    """Return (slug, module_id) for host base tabs in render_slot_tabs."""
    if slot_name == "activity.detail.tabs":
        return ("laps" if "Tours" in title else "overview"), "activities"
    if slot_name == "dashboard.tabs":
        return "load", "dashboard"
    host = slot_name.split(".", 1)[0]
    mod = "activities" if host == "activity" else host
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "main"
    return slug, mod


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


def render_back_button(label: str, page_id: str, *, key: Optional[str] = None) -> None:
    """Render a compact 1-tap navigation back button if target page exists in _page_map."""
    page_map = st.session_state.get("_page_map") or {}
    target = page_map.get(page_id)
    if target is None:
        return
    if st.button(f"← {label}", key=key or f"back_to_{page_id}"):
        tel = _telemetry()
        if tel is not None:
            tel.track("nav.back", "click", category="navigation", metadata={"to": page_id})
        st.switch_page(target)


_MOBILE_NAV_LABELS: Dict[str, str] = {
    "home": "🏔️ Accueil",
    "dashboard": "📊 Dash",
    "activities": "🏃 Act.",
    "analytics": "📈 Stats",
    "climbs": "🧗 Mont.",
    "similar_activities": "🔄 Simil.",
    "planner": "📅 Plan",
    "race_pacing": "⛰️ Pace",
    "athlete": "👤 Profil",
    "settings": "⚙️ Regl.",
}

_SECONDARY_TO_PARENT: Dict[str, str] = {
    "activity_detail": "activities",
    "session_detail": "planner",
    "session_creator": "planner",
}


def render_mobile_nav(current_page_id: str) -> None:
    """Render a 1-tap horizontal quick-nav bar shown on mobile (<= 768px) and hidden on desktop."""
    page_map = st.session_state.get("_page_map") or {}
    items = [(pid, lbl) for pid, lbl in _MOBILE_NAV_LABELS.items() if pid in page_map]
    if len(items) < 2:
        return

    parent_id = _SECONDARY_TO_PARENT.get(current_page_id, current_page_id)
    ids = [pid for pid, _ in items]
    labels = {pid: lbl for pid, lbl in items}
    default_id = parent_id if parent_id in labels else ids[0]

    with st.container():
        st.markdown('<div class="rm-mobile-nav-marker"></div>', unsafe_allow_html=True)
        chosen = st.segmented_control(
            "Navigation",
            options=ids,
            default=default_id,
            format_func=lambda pid: labels[pid],
            selection_mode="single",
            key=f"_mobile_nav_{current_page_id}",
            label_visibility="collapsed",
        )
        if chosen and chosen != parent_id and chosen in page_map:
            tel = _telemetry()
            if tel is not None:
                tel.track(
                    "nav.mobile",
                    "switch",
                    category="navigation",
                    metadata={"from": current_page_id, "to": chosen},
                )
            st.switch_page(page_map[chosen])


def select_athlete(api: Any, *, key: str = "global_athlete_id") -> Optional[str]:
    """Unified athlete selector persisted in session_state across pages.

    When only one athlete exists, auto-selects it without wasting vertical space
    on mobile screens; renders the dropdown when multiple athletes exist.
    """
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
    if len(labels) == 1:
        sole_id = options[labels[0]]
        st.session_state["selected_athlete_id"] = sole_id
        return sole_id

    current_id = st.session_state.get("selected_athlete_id")
    default_idx = 0
    if current_id:
        for idx, lbl in enumerate(labels):
            if options[lbl] == current_id:
                default_idx = idx
                break

    chosen_label = st.selectbox("Athlète", labels, index=default_idx, key=key)
    chosen_id = options[chosen_label]
    prev_id = st.session_state.get("selected_athlete_id")
    st.session_state["selected_athlete_id"] = chosen_id
    if prev_id and prev_id != chosen_id:
        tel = _telemetry()
        if tel is not None:
            tel.track("athlete.select", "change", athlete_id=chosen_id, metadata={"prev_id": str(prev_id)})
    return chosen_id


def select_sports(
    api: Any,
    available_sports: Sequence[str],
    *,
    key: str,
    label: str = "Sports inclus",
    module_id: str = "core",
    default_sports: Optional[Sequence[str]] = None,
) -> list[str]:
    """Unified canonical sport multiselect defaulting to configured analytics sports."""
    options = sort_sport_codes(available_sports)
    if not options:
        return []
    configured = list(default_sports) if default_sports is not None else load_configured_default_sports(api)
    defaults = [s for s in options if s in set(configured)]
    if not defaults:
        defaults = list(options)
    chosen = st.multiselect(
        label,
        options=options,
        default=defaults,
        format_func=sport_label,
        key=key,
    )
    tel = getattr(api, "telemetry", None)
    if tel is not None:
        tel.track_value_change(
            key,
            tuple(chosen),
            feature="sports.filter_change",
            module_id=module_id,
            metadata={"count": len(chosen)},
        )
    return list(chosen)


def render_slot_tabs(
    api: Any,
    base_tabs: Sequence[Tuple[str, Any]],
    slot_name: str,
    context: Dict[str, Any],
) -> None:
    """Render lazy host + module slot tabs (only the active tab executes & mounts charts)."""
    contributions: list[SlotContribution] = api.registry.slots_for(slot_name)
    entries: list[Tuple[str, Any, str, str]] = [
        (title, fn, *_base_tab_meta(slot_name, title)) for title, fn in base_tabs
    ] + [
        (
            c.title,
            (lambda _c=c: _c.render(api, context)),
            c.module_id or re.sub(r"[^a-z0-9]+", "_", c.title.lower()).strip("_") or "slot",
            c.module_id or "core",
        )
        for c in contributions
    ]
    if not entries:
        return
    if len(entries) == 1:
        title, fn, slug, mod_id = entries[0]
        t0 = time.perf_counter()
        fn()
        tel = getattr(api, "telemetry", None)
        if tel is not None:
            tel.track_tab_view(
                slot_name, slug, module_id=mod_id, tab_label=title, duration_ms=(time.perf_counter() - t0) * 1000.0
            )
        return

    labels = [title for title, _, _, _ in entries]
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
    for title, render_fn, slug, mod_id in entries:
        if title == active_label:
            t0 = time.perf_counter()
            render_fn()
            tel = getattr(api, "telemetry", None)
            if tel is not None:
                tel.track_tab_view(
                    slot_name,
                    slug,
                    module_id=mod_id,
                    tab_label=title,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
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
