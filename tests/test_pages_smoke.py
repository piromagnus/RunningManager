"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Opens every page and every tab on a small Garmin + Strava dataset, and fails on any exception.

Catches what unit tests miss: this is how the GPS map crash and the seven NaT crashes would have been seen.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.metrics.fast_rebuild import rebuild_cache_parallel
from core.storage.duckdb_store import DuckDBStore
from modules import all_module_manifests
from tests.test_storage_integrity import activity, make_config

CORE_PAGES = ("home", "athlete", "settings")
SCRIPT = """
import streamlit as st
from core.api import create_core_api
from core.pages import render_athlete_page, render_home_page, render_settings_page
from modules import all_module_manifests
from tests.test_storage_integrity import make_config
from pathlib import Path

api = create_core_api(make_config(Path(st.session_state["data_root"])), auto_migrate=False,
                      manifests=all_module_manifests())
st.session_state["core_api"] = api
st.session_state["app_config"] = api.config
pages = {"home": render_home_page, "athlete": render_athlete_page, "settings": render_settings_page}
pages |= {p.page_id: p.render for p in api.registry.enabled_pages()}
try:
    pages[st.session_state["page_id"]](api)
finally:
    api.close()
"""


def _hilly_run(start: str, n: int = 1800) -> pd.DataFrame:
    t = np.arange(n)
    return pd.DataFrame(
        {
            "timestamp": [d.isoformat() for d in pd.date_range(start, periods=n, freq="s", tz="UTC")],
            "hr": 140 + 15 * np.sin(t / 200),
            "paceKmh": 10 + np.sin(t / 90),
            "elevationM": 300 + 80 * np.sin(t / 280),
            "cadence": 85.0,
            "lat": 45.18 + t * 2.5e-5,
            "lon": 5.72 + 1e-3 * np.sin(t / 300),
        }
    )


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Strava dates first and Garmin dates next: the mix that turned Garmin dates into NaT."""
    root = tmp_path_factory.mktemp("smoke")
    store = DuckDBStore(root)
    rows = [
        activity("s1", source="strava", sportType="TrailRun", startTime="2026-12-20T09:00:00Z", distanceKm=5.0),
        activity("s2", source="strava", sportType="Ride", startTime="2026-12-22T09:00:00Z", distanceKm=5.0),
        activity("g1", sportType="TRAIL_RUN", startTime="2026-12-27 09:00:00", distanceKm=5.0),
        activity("g2", sportType="RUN", startTime="2026-12-29 09:00:00", distanceKm=5.0),
        activity("gym", sportType="BOULDERING", startTime="2026-12-30 19:00:00", distanceKm=None, ascentM=None),
        activity("empty", sportType="RUN", startTime="2026-12-31 09:00:00", hasTimeseries=False),
    ]
    store.write_table("activities", pd.DataFrame(rows))
    store.write_table("athletes", pd.DataFrame([{"athleteId": "a1", "name": "Test", "hrRest": 50, "hrMax": 190}]))
    for row in rows[:5]:
        ts = _hilly_run(str(row["startTime"]).replace(" ", "T").rstrip("Z"))
        indoor = row["activityId"] == "gym"
        store.write_activity_dataset("timeseries", row["activityId"], ts.assign(lat=None, lon=None) if indoor else ts)
    lap = {"activityId": "g1", "lapIndex": 1, "timeSec": 600.0, "distanceKm": 1.7, "avgSpeedKmh": 10.2, "avgHr": 148.0}
    store.write_activity_dataset("laps", "g1", pd.DataFrame([lap, {**lap, "lapIndex": 2, "avgHr": None}]))
    rebuild_cache_parallel(store, make_config(root), max_workers=1)
    store.close()
    return root


def _open(root: Path, page_id: str, **state: Any) -> AppTest:
    at = AppTest.from_string(SCRIPT, default_timeout=60)
    for key, value in {"data_root": str(root), "page_id": page_id, **state}.items():
        at.session_state[key] = value
    at.run()
    problems = [e.value for e in at.exception] + [e.value for e in at.error]
    assert not problems, f"{page_id} {state}: {problems}"
    return at


def _tabs(at: AppTest) -> list[tuple[str, str]]:
    """Return (widget key, label) of every lazy tab. Streamlit sends the emoji of a label separately."""
    groups = [g for g in at.get("button_group") if str(g.key).startswith("_lazy_tab_")]
    return [(g.key, f"{o.content_icon} {o.content}".strip()) for g in groups for o in g.options]


def _page_ids() -> list[str]:
    return [*CORE_PAGES, *(p.page_id for m in all_module_manifests() for p in m.pages)]


@pytest.mark.parametrize("page_id", _page_ids())
def test_every_page_and_tab_opens(data_root: Path, page_id: str) -> None:
    state = {"selected_activity_id": "g1", "activity_detail_id": "g1"}
    at = _open(data_root, page_id, **state)
    if page_id != "activity_detail":
        for key, label in _tabs(at):
            _open(data_root, page_id, **state, **{key: label})


@pytest.mark.parametrize("activity_id", ["g1", "s1", "gym", "empty"])
def test_every_activity_tab_opens(data_root: Path, activity_id: str) -> None:
    state = {"selected_activity_id": activity_id, "activity_detail_id": activity_id}
    tabs = _tabs(_open(data_root, "activity_detail", **state))
    labels = " ".join(label for _, label in tabs)
    for feature in ("Carte", "Tours", "Pacing", "Intervalles", "Zones HR", "Profil Vitesse", "Montées", "Similaires"):
        assert feature in labels, f"tab {feature!r} is missing"
    for key, label in tabs:
        at = _open(data_root, "activity_detail", **state, **{key: label})
        assert at.session_state[key] == label
        if activity_id == "g1" and "Tours" in label:
            assert at.dataframe[0].value["Tour"].tolist() == [1, 2]
        if activity_id == "g1" and "Carte" in label:
            assert at.get("deck_gl_json_chart"), "the GPS map is missing"
