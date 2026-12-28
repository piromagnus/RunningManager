"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

RunningManager Streamlit Shell (< 85 lines).
Bootstraps CoreAPI (DuckDB + Parquet ZSTD), loads enabled modules from
ModuleRegistry, and constructs responsive top st.navigation dynamically.
"""

from __future__ import annotations

from typing import Callable, Dict, List

import streamlit as st

from core.api import CoreAPI, get_core_api
from core.pages import render_athlete_page, render_home_page, render_settings_page
from core.ui.components import render_mobile_nav
from core.ui.theme import apply_theme
from modules import all_module_manifests
from utils.auth_state import init_session_state
from utils.formatting import set_locale

# Detail / sub-workflow pages kept after primary destinations in top nav
_SECONDARY_PAGE_IDS = frozenset({"activity_detail", "session_detail", "session_creator"})


def _make_page_fn(
    api: CoreAPI, page_id: str, render_fn: Callable[[CoreAPI], None]
) -> Callable[[], None]:
    def _run() -> None:
        render_mobile_nav(page_id)
        render_fn(api)

    return _run


def main() -> None:
    st.set_page_config(
        page_title="Running Manager",
        page_icon="🏔️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    set_locale("fr_FR")
    init_session_state()
    apply_theme()

    api = get_core_api(manifests=all_module_manifests())
    st.session_state["app_config"] = api.config
    st.session_state["core_api"] = api

    page_map: Dict[str, st.Page] = {}
    home_page = st.Page(
        _make_page_fn(api, "home", render_home_page),
        title="Accueil",
        icon="🏔️",
        url_path="home",
    )
    athlete_page = st.Page(
        _make_page_fn(api, "athlete", render_athlete_page),
        title="Athlète",
        icon="👤",
        url_path="athlete",
    )
    settings_page = st.Page(
        _make_page_fn(api, "settings", render_settings_page),
        title="Settings",
        icon="⚙️",
        url_path="settings",
    )
    page_map["home"] = home_page
    page_map["athlete"] = athlete_page
    page_map["settings"] = settings_page

    primary_pages: List[st.Page] = [home_page]
    secondary_pages: List[st.Page] = []

    for spec in api.registry.enabled_pages():
        page = st.Page(
            _make_page_fn(api, spec.page_id, spec.render),
            title=spec.title,
            icon=spec.icon,
            url_path=spec.url_path or spec.page_id,
        )
        page_map[spec.page_id] = page
        if spec.page_id in _SECONDARY_PAGE_IDS or spec.hidden:
            secondary_pages.append(page)
        else:
            primary_pages.append(page)

    nav_pages = [*primary_pages, athlete_page, settings_page, *secondary_pages]
    st.session_state["_page_map"] = page_map
    st.navigation(nav_pages, position="top").run()


if __name__ == "__main__":
    main()
