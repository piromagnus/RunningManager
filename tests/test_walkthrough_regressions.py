"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Shift-left regression suite from exhaustive 11-page walkthrough.
Every test below was verified RED before its corresponding fix:
  - W1: Settings crashes when ENCRYPTION_KEY is missing/invalid (GarminImportService.has_encryption_key)
  - W2: Activities Reset / Load More crashes with StreamlitAPIException(scope="fragment")
  - W3: Planner INTERVAL_SIMPLE crashes with TypeError on render_interval_editor()
  - W4: Planner editing existing session with NaN ascent/duration/distance crashes with ValueError
  - W5: Race Pacing aid stations parser crashes with ValueError on invalid input
  - W6: Planner week_view delete / save-template crashes with AttributeError (.clear() on lambda)
  - W7: Planner week_view edit / + day button state ("planner_edit") wired to editor
  - W8: Shift-left AST guard (render_interval_editor signature + no st.rerun(scope="fragment"))
"""

from __future__ import annotations

import ast
import datetime as dt
import inspect
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from core.api import create_core_api
from core.config import Config
from modules import all_module_manifests
from persistence.repositories import ActivitiesRepo, AthletesRepo, PlannedSessionsRepo, ThresholdsRepo
from services.garmin_import_api import GarminImportService


def _make_config(tmp_path: Path, *, encryption_key: str | None = None) -> Config:
    for sub in ("timeseries", "metrics_ts", "speed_profil"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return Config(
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=tmp_path,
        encryption_key=encryption_key,
        timeseries_dir=tmp_path / "timeseries",
        raw_strava_dir=tmp_path / "raw" / "strava",
        laps_dir=tmp_path / "laps",
        mapbox_token=None,
        metrics_ts_dir=tmp_path / "metrics_ts",
        speed_profile_dir=tmp_path / "speed_profil",
        n_cluster=5,
    )


def _run_page_script(
    tmp_path: Path,
    body: str,
    *,
    encryption_key: str | None = None,
    extra_state: dict[str, Any] | None = None,
) -> AppTest:
    state_lines = "\n".join(
        f"st.session_state[{k!r}] = {v!r}" for k, v in (extra_state or {}).items()
    )
    script = f"""
import datetime as dt
from pathlib import Path
import pandas as pd
import streamlit as st
from core.api import create_core_api
from core.config import Config
from modules import all_module_manifests

tmp = Path({str(tmp_path)!r})
cfg = Config(
    strava_client_id=None,
    strava_client_secret=None,
    strava_redirect_uri=None,
    data_dir=tmp,
    encryption_key={encryption_key!r},
    timeseries_dir=tmp / "timeseries",
    raw_strava_dir=tmp / "raw" / "strava",
    laps_dir=tmp / "laps",
    mapbox_token=None,
    metrics_ts_dir=tmp / "metrics_ts",
    speed_profile_dir=tmp / "speed_profil",
    n_cluster=5,
)
api = create_core_api(cfg, auto_migrate=False, manifests=all_module_manifests())
st.session_state["core_api"] = api
st.session_state["app_config"] = cfg
st.session_state["_page_map"] = {{}}
{state_lines}
try:
{body}
finally:
    api.close()
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    return at


def test_w1_settings_and_garmin_service_do_not_crash_without_encryption_key(tmp_path: Path) -> None:
    """W1: Missing/invalid ENCRYPTION_KEY must return False/disconnected instead of crashing Settings."""
    cfg_none = _make_config(tmp_path, encryption_key=None)
    cfg_bad = _make_config(tmp_path, encryption_key="not-a-valid-fernet-key")
    api = create_core_api(cfg_none, auto_migrate=False, manifests=all_module_manifests())
    try:
        AthletesRepo(api.store).create({"athleteId": "ath-1", "name": "Pierre", "hrRest": 50, "hrMax": 190})
        svc_none = GarminImportService(storage=api.store, config=cfg_none)
        svc_bad = GarminImportService(storage=api.store, config=cfg_bad)
        assert svc_none.has_encryption_key is False
        assert svc_none.connection_info().connected is False
        assert svc_bad.has_encryption_key is False
        assert svc_bad.connection_info().connected is False
    finally:
        api.close()

    at = _run_page_script(
        tmp_path,
        "    from core.pages.settings import render_settings_page\n    render_settings_page(api)",
        encryption_key=None,
    )
    assert not at.exception, f"Settings crashed without ENCRYPTION_KEY: {at.exception}"
    assert any("ENCRYPTION_KEY" in w.value for w in at.warning)


def test_w2_activities_reset_button_does_not_crash_on_rerun(tmp_path: Path) -> None:
    """W2: Clicking 'Réinitialiser' in Activities must not raise StreamlitAPIException(scope='fragment')."""
    cfg = _make_config(tmp_path)
    api = create_core_api(cfg, auto_migrate=False)
    try:
        AthletesRepo(api.store).create({"athleteId": "ath-1", "name": "Pierre", "hrRest": 50, "hrMax": 190})
        ActivitiesRepo(api.store).create(
            {
                "activityId": "act-1",
                "athleteId": "ath-1",
                "source": "garmin",
                "sportType": "RUN",
                "name": "Morning Run",
                "startTime": "2026-12-20T08:00:00Z",
                "distanceKm": 10.0,
                "elapsedSec": 3000,
                "movingSec": 2950,
                "ascentM": 120,
            }
        )
    finally:
        api.close()

    at = _run_page_script(
        tmp_path,
        "    from modules.activities.page import render_activities_page\n    render_activities_page(api)",
    )
    assert not at.exception
    at.button(key="act_reset_0").click().run()
    assert not at.exception, f"Activities Reset crashed: {at.exception}"


def test_w3_w4_w7_planner_interval_editor_nan_fields_and_card_edit_state(tmp_path: Path) -> None:
    """W3/W4/W7: Planner handles INTERVAL_SIMPLE, NaN numeric fields on edit, and week_view 'planner_edit'."""
    cfg = _make_config(tmp_path)
    api = create_core_api(cfg, auto_migrate=False)
    try:
        AthletesRepo(api.store).create({"athleteId": "ath-1", "name": "Pierre", "hrRest": 50, "hrMax": 190})
        ThresholdsRepo(api.store).create(
            {"athleteId": "ath-1", "name": "Seuil", "hrMin": 160, "hrMax": 175, "speedKmh": 14.5}
        )
        sid = PlannedSessionsRepo(api.store).create(
            {
                "athleteId": "ath-1",
                "date": dt.date.today().isoformat(),
                "type": "INTERVAL_SIMPLE",
                "plannedDistanceKm": float("nan"),
                "plannedDurationSec": float("nan"),
                "plannedAscentM": float("nan"),
                "notes": float("nan"),
                "stepsJson": float("nan"),
            }
        )
    finally:
        api.close()

    # W3: Selecting INTERVAL_SIMPLE renders interval editor without TypeError
    at_int = _run_page_script(
        tmp_path,
        "    from modules.planner.page import render_planner_page\n    render_planner_page(api)",
        extra_state={"pl_sess_type": "INTERVAL_SIMPLE"},
    )
    assert not at_int.exception, f"Planner INTERVAL_SIMPLE crashed: {at_int.exception}"

    # W4 + W7: Editing an existing session via week_view's `planner_edit` dict with NaN numeric fields
    at_edit = _run_page_script(
        tmp_path,
        "    from modules.planner.page import render_planner_page\n    render_planner_page(api)",
        extra_state={"planner_edit": {"mode": "edit", "plannedSessionId": sid}},
    )
    assert not at_edit.exception, f"Planner edit with NaN fields crashed: {at_edit.exception}"
    assert any("Supprimer" in b.label for b in at_edit.button)


def test_w5_race_pacing_invalid_aid_stations_shows_error_not_crash(tmp_path: Path) -> None:
    """W5: Invalid aid-station input (e.g. '10, abc') shows a validation error instead of crashing."""
    cfg = _make_config(tmp_path)
    api = create_core_api(cfg, auto_migrate=False)
    api.close()

    body = """
    from modules.race_pacing.page import render_race_pacing_page
    if "rp_segments" not in st.session_state:
        st.session_state["rp_race_name"] = "Test Race"
        st.session_state["rp_aid_km"] = []
        st.session_state["rp_segments"] = pd.DataFrame(
            [{"segmentId": 1, "distanceKm": 5.0, "ascentM": 100.0, "timeSec": 1800.0}]
        )
        st.session_state["rp_metrics"] = pd.DataFrame(
            {
                "cumulated_distance": [0.0, 5.0, 10.0],
                "elevationM_ma_5": [100.0, 200.0, 150.0],
                "grade_ma_10": [0.0, 0.02, -0.01],
            }
        )
    render_race_pacing_page(api)
"""
    at = _run_page_script(tmp_path, body)
    assert not at.exception
    # Second text input is aid stations
    aid_input = next(t for t in at.text_input if "Ravitaillements" in t.label)
    aid_input.set_value("10, abc")
    apply_btn = next(b for b in at.button if "ravitaillements" in b.label.lower())
    apply_btn.click().run()
    assert not at.exception, f"Race Pacing crashed on invalid aid stations: {at.exception}"
    assert at.error, "Expected user-facing validation error for invalid aid stations"


def test_w6_planner_week_view_delete_and_save_template_work_with_plain_callables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """W6: Clicking delete or save-template on a week_view card must not crash on .clear()."""
    from services.planner_service import PlannerService
    from services.session_templates_service import SessionTemplatesService
    from widgets.week_view import render_week_view

    cfg = _make_config(tmp_path)
    api = create_core_api(cfg, auto_migrate=False)
    try:
        AthletesRepo(api.store).create({"athleteId": "ath-1", "name": "Pierre", "hrRest": 50, "hrMax": 190})
        today = dt.date.today()
        sessions_repo = PlannedSessionsRepo(api.store)
        sid = sessions_repo.create(
            {
                "athleteId": "ath-1",
                "date": today.isoformat(),
                "type": "FUNDAMENTAL_ENDURANCE",
                "plannedDistanceKm": 10.0,
                "plannedDurationSec": 3600,
                "plannedAscentM": 150,
                "notes": "Easy run",
                "stepsJson": "",
            }
        )
        planner_svc = PlannerService(api.store)
        tpl_svc = SessionTemplatesService(api.store)
        week_start = dt.datetime.combine(today - dt.timedelta(days=today.weekday()), dt.time.min)
        week_end = week_start + dt.timedelta(days=6)

        for target_key in (f"save-template-{sid}", f"delete-{sid}"):
            reran = {"called": False}

            class _StopRerun(Exception):
                pass

            monkeypatch.setattr("widgets.week_view.st.subheader", lambda *a, **k: None)
            monkeypatch.setattr("widgets.week_view.st.segmented_control", lambda *a, **k: "Liste compacte")
            monkeypatch.setattr("widgets.week_view.st.markdown", lambda *a, **k: None)
            monkeypatch.setattr("widgets.week_view.st.caption", lambda *a, **k: None)
            monkeypatch.setattr("widgets.week_view.st.info", lambda *a, **k: None)
            monkeypatch.setattr(
                "widgets.week_view.st.button",
                lambda *a, **k: k.get("key") == target_key,
            )

            def _fake_rerun() -> None:
                reran["called"] = True
                raise _StopRerun()

            monkeypatch.setattr("widgets.week_view.st.rerun", _fake_rerun)
            with pytest.raises(_StopRerun):
                render_week_view(
                    athlete_id="ath-1",
                    week_start=week_start,
                    week_end=week_end,
                    sessions_repo=sessions_repo,
                    planner=planner_svc,
                    session_templates=tpl_svc,
                    get_sessions_df_cached=lambda: sessions_repo.list(athleteId="ath-1"),
                    get_session_templates_cached=lambda: api.store.read_csv("session_templates.csv"),
                )
            assert reran["called"] is True

        assert len(tpl_svc.list("ath-1")) == 1
        assert sessions_repo.get(sid) is None
    finally:
        api.close()


def test_w8_shift_left_ast_guards_for_interval_editor_and_fragment_rerun() -> None:
    """W8: Static shift-left checks preventing recurrence across the entire codebase."""
    from ui.interval_editor import render_interval_editor

    sig = inspect.signature(render_interval_editor)
    repo_root = Path(__file__).resolve().parents[1]

    for folder in (repo_root / "core", repo_root / "modules"):
        for py_file in sorted(folder.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
                )
                # 1. Validate render_interval_editor() call signature
                if fn_name == "render_interval_editor":
                    pos = [object() for _ in node.args]
                    kw = {k.arg: object() for k in node.keywords if k.arg is not None}
                    try:
                        sig.bind(*pos, **kw)
                    except TypeError as exc:
                        pytest.fail(
                            f"Invalid render_interval_editor() call at "
                            f"{py_file.relative_to(repo_root)}:{node.lineno}: {exc}"
                        )
                # 2. Ban st.rerun(scope="fragment") which crashes outside active fragment reruns
                if fn_name == "rerun":
                    for k in node.keywords:
                        if k.arg == "scope" and isinstance(k.value, ast.Constant) and k.value.value == "fragment":
                            pytest.fail(
                                f"Avoid st.rerun(scope='fragment') at "
                                f"{py_file.relative_to(repo_root)}:{node.lineno} (use st.rerun())"
                            )
                # 3. Ban deprecated Streamlit `use_container_width` (use width='stretch'/'content')
                for k in node.keywords:
                    if k.arg == "use_container_width":
                        pytest.fail(
                            f"Deprecated use_container_width at "
                            f"{py_file.relative_to(repo_root)}:{node.lineno} (use width='stretch')"
                        )

    # 4. Ban deprecated pandas fillna(method=...) and datetime.utcnow() across app/services
    for folder in (repo_root / "core", repo_root / "modules", repo_root / "services", repo_root / "widgets"):
        for py_file in sorted(folder.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            assert "fillna(method=" not in src, f"Deprecated fillna(method=...) in {py_file.relative_to(repo_root)}"
            assert "datetime.utcnow(" not in src, f"Deprecated datetime.utcnow() in {py_file.relative_to(repo_root)}"
