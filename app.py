"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

RunningManager Streamlit Shell (< 75 lines).
Bootstraps CoreAPI (DuckDB + Parquet ZSTD), loads enabled modules from
ModuleRegistry, and constructs st.navigation dynamically.
"""

from __future__ import annotations

from typing import Callable, Dict

import streamlit as st

from core.api import CoreAPI, get_core_api
from core.pages import render_athlete_page, render_home_page, render_settings_page
from core.ui.theme import apply_theme
from modules import all_module_manifests
from utils.auth_state import init_session_state
from utils.formatting import set_locale


def _make_page_fn(api: CoreAPI, render_fn: Callable[[CoreAPI], None]) -> Callable[[], None]:
    def _run() -> None:
        render_fn(api)

    return _run


def main() -> None:
    st.set_page_config(page_title="Running Manager", layout="wide")
    set_locale("fr_FR")
    init_session_state()
    apply_theme()

    api = get_core_api(manifests=all_module_manifests())
    st.session_state["app_config"] = api.config
    st.session_state["core_api"] = api

    page_map: Dict[str, st.Page] = {}
    core_pages = [
        ("home", st.Page(_make_page_fn(api, render_home_page), title="Running Manager", icon="🏔️", url_path="home")),
        ("athlete", st.Page(_make_page_fn(api, render_athlete_page), title="Athlete", icon="👤", url_path="athlete")),
        (
            "settings",
            st.Page(_make_page_fn(api, render_settings_page), title="Settings", icon="⚙️", url_path="settings"),
        ),
    ]
    for pid, p in core_pages:
        page_map[pid] = p

    nav_pages = [core_pages[0][1]]
    for spec in api.registry.enabled_pages():
        page = st.Page(
            _make_page_fn(api, spec.render),
            title=spec.title,
            icon=spec.icon,
            url_path=spec.url_path or spec.page_id,
        )
        page_map[spec.page_id] = page
        nav_pages.append(page)
    nav_pages.extend([core_pages[1][1], core_pages[2][1]])

    st.session_state["_page_map"] = page_map
    st.navigation(nav_pages).run()


if __name__ == "__main__":
    main()
