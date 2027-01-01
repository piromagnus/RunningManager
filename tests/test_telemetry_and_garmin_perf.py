"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Tests for action logging / usage telemetry (dual sinks, secret redaction,
rerun deduplication, used-vs-unused feature catalog, AST guard) and Garmin
sync performance optimizations (concurrent fetch, redundant call skip,
single-batch persistence, unchanged-row zero-write fast path).
"""

from __future__ import annotations

import ast
import datetime as dt
import inspect
import json
import time
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet

from core.api import create_core_api
from core.config import Config
from core.events import ActivitiesImported
from core.storage.duckdb_store import DuckDBStore
from core.telemetry import FEATURE_CATALOG, TelemetryService, sanitize_metadata
from modules import all_module_manifests
from services.garmin_import_api import GarminImportService


def _make_config(tmp_path: Path) -> Config:
    for sub in ("timeseries", "metrics_ts", "speed_profil"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return Config(
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=tmp_path,
        encryption_key=Fernet.generate_key().decode("ascii"),
        timeseries_dir=tmp_path / "timeseries",
        raw_strava_dir=tmp_path / "raw" / "strava",
        laps_dir=tmp_path / "laps",
        mapbox_token=None,
        metrics_ts_dir=tmp_path / "metrics_ts",
        speed_profile_dir=tmp_path / "speed_profil",
        n_cluster=5,
        garmin_email=None,
        garmin_password=None,
        garmin_token_store=tmp_path / "garmin_tokens",
    )


def test_telemetry_records_dual_sinks_redacts_secrets_and_computes_unused_features(
    tmp_path: Path,
) -> None:
    store = DuckDBStore(base_dir=tmp_path)
    try:
        tel = TelemetryService(store=store)
        assert tel.enabled is True

        # 1. Secret redaction invariant
        eid = tel.track(
            "garmin.connect",
            "connect",
            module_id="integrations_garmin",
            metadata={
                "domain": "garmin.com",
                "password": "ultra-secret-password",
                "mfa_code": "654321",
                "email": "runner@example.com",
                "nested": {"access_token": "tok-xyz", "safe_flag": True},
            },
        )
        assert eid is not None

        raw_jsonl = tel.log_path.read_text(encoding="utf-8")
        assert "ultra-secret-password" not in raw_jsonl
        assert "654321" not in raw_jsonl
        assert "runner@example.com" not in raw_jsonl
        assert "tok-xyz" not in raw_jsonl
        parsed = json.loads(raw_jsonl.strip().splitlines()[-1])
        assert parsed["metadata"]["password"] == "[REDACTED]"
        assert parsed["metadata"]["nested"]["access_token"] == "[REDACTED]"
        assert parsed["metadata"]["nested"]["safe_flag"] is True

        # 2. Measure context manager records duration_ms on ok and status=error on failure
        with tel.measure("activities.open_detail", "click", module_id="activities") as extra:
            extra["activity_id"] = "act-1"
            time.sleep(0.005)

        with pytest.raises(RuntimeError, match="boom"):
            with tel.measure("race_pacing.segment_gpx", "segment", module_id="race_pacing"):
                raise RuntimeError("boom")

        # 3. Usage summary separates used vs unused features cleanly
        summary = tel.usage_summary(days=30)
        assert summary["total_events"] == 3
        assert summary["errors_count"] == 1
        used_features = set(summary["used_df"]["feature"].tolist())
        unused_features = set(summary["unused_df"]["feature"].tolist())
        assert {"garmin.connect", "activities.open_detail", "race_pacing.segment_gpx"}.issubset(used_features)
        assert "planner.save_week_template" in unused_features
        assert used_features.isdisjoint(unused_features)
        assert summary["used_features_count"] == 3
        assert summary["total_features_count"] == len(FEATURE_CATALOG)

        # 4. Toggle off stops recording; export & purge work
        tel.set_enabled(False)
        assert tel.enabled is False
        assert tel.track("page.home", "view") is None
        assert len(tel.recent_events()) == 3
        assert len(tel.export_jsonl_bytes()) > 0
        removed = tel.purge()
        assert removed == 3
        assert tel.recent_events().empty
    finally:
        store.close()


def test_telemetry_wires_registry_eventbus_and_deduplicates_page_tab_reruns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    api = create_core_api(cfg, auto_migrate=False, manifests=all_module_manifests())
    try:
        fake_state: dict[str, Any] = {}
        monkeypatch.setattr("core.telemetry._get_streamlit_session_state", lambda: fake_state)

        # Deduplicate repeated page reruns on same page, log on page switch
        assert api.telemetry.track_page_view("activities", module_id="activities", duration_ms=12.4) is not None
        assert api.telemetry.track_page_view("activities", module_id="activities", duration_ms=8.1) is None
        assert api.telemetry.track_page_view("dashboard", module_id="dashboard", duration_ms=15.0) is not None

        # Deduplicate repeated lazy tab reruns, log on tab switch
        assert api.telemetry.track_tab_view("dashboard.tabs", "load", module_id="dashboard") is not None
        assert api.telemetry.track_tab_view("dashboard.tabs", "load", module_id="dashboard") is None
        assert api.telemetry.track_tab_view("dashboard.tabs", "hr_zones", module_id="hr_zones") is not None

        # Registry toggle + preset emit telemetry automatically
        api.registry.set_enabled("planner", False)
        api.registry.set_preset(["activities", "dashboard"], preset_name="essential")

        # EventBus publish emits telemetry automatically
        api.events.publish(ActivitiesImported(athlete_id="ath-1", activity_ids=("a1",), source="garmin_api"))

        ev_df = api.telemetry.recent_events(limit=50)
        features = set(ev_df["feature"].tolist())
        assert "page.activities" in features
        assert "page.dashboard" in features
        assert "tab.dashboard.tabs.load" in features
        assert "tab.dashboard.tabs.hr_zones" in features
        assert "settings.module_toggle" in features
        assert "settings.module_preset" in features
        assert "event.ActivitiesImported" in features
        assert int((ev_df["feature"] == "page.activities").sum()) == 1
        assert int((ev_df["feature"] == "tab.dashboard.tabs.load").sum()) == 1

        # Usage summary with registry includes all registered modules
        summary = api.telemetry.usage_summary(days=30, registry=api.registry)
        mod_ids = set(summary["modules_df"]["module_id"].tolist())
        assert {"core", "activities", "dashboard", "planner", "hr_zones", "speed_profile"}.issubset(mod_ids)
    finally:
        api.close()


def test_shift_left_every_module_and_interactive_ui_has_telemetry_coverage() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    catalog_modules = {spec.module_id for spec in FEATURE_CATALOG}
    for manifest in all_module_manifests():
        assert manifest.id in catalog_modules, f"Module '{manifest.id}' missing from FEATURE_CATALOG"

    # Shift-left AST guard: interactive pages/slots with buttons must reference telemetry
    interactive_paths = [
        repo_root / "core/pages/home.py",
        repo_root / "core/pages/athlete.py",
        repo_root / "core/pages/settings.py",
        repo_root / "modules/activities/page.py",
        repo_root / "modules/activities/detail_page.py",
        repo_root / "modules/planner/page.py",
        repo_root / "modules/planner/subpages.py",
        repo_root / "modules/planner/slots.py",
        repo_root / "modules/race_pacing/page.py",
        repo_root / "modules/race_pacing/slots.py",
        repo_root / "modules/climbs/page.py",
        repo_root / "modules/climbs/slots.py",
        repo_root / "modules/similar_activities/page.py",
        repo_root / "modules/similar_activities/slots.py",
        repo_root / "modules/integrations_garmin/slots.py",
        repo_root / "modules/integrations_strava/slots.py",
    ]
    for path in interactive_paths:
        src = path.read_text(encoding="utf-8")
        assert "telemetry" in src, f"{path.relative_to(repo_root)} has interactive controls without telemetry"

    # Core architecture invariant: core/telemetry.py must never import modules.*
    tree = ast.parse((repo_root / "core/telemetry.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("modules"), f"core/telemetry.py must not import {node.module}"

    # Sanitizer caps long strings
    assert len(sanitize_metadata({"note": "x" * 500})["note"]) <= 160


def test_garmin_sync_skips_redundant_get_activity_runs_concurrently_and_batches_writes(
    tmp_path: Path,
) -> None:
    """Verify Garmin sync optimizations:
    1. Rich summaries skip redundant get_activity() HTTP calls (-50% HTTP requests).
    2. Activity details are fetched concurrently across workers.
    3. Re-syncing unchanged existing activities triggers 0 state table rewrites.
    4. Detailed timings_ms and progress_callback stages are reported.
    """
    cfg = _make_config(tmp_path)
    store = DuckDBStore(base_dir=tmp_path)
    try:
        now = dt.datetime.now(dt.timezone.utc)
        rich_summaries = [
            {
                "activityId": 2000 + i,
                "activityName": f"Sortie {i}",
                "description": f"Notes {i}",
                "activityTypeDTO": {"typeKey": "trail_running"},
                "startTimeGMT": (now - dt.timedelta(hours=i + 1)).isoformat(),
                "startTimeLocal": (now - dt.timedelta(hours=i + 1)).isoformat(),
                "distance": 10000.0 + i * 100,
                "duration": 3600.0,
                "movingDuration": 3500.0,
                "elevationGain": 250.0,
                "averageHR": 148.0,
                "maxHR": 175.0,
            }
            for i in range(8)
        ]

        class _FakeInner:
            def dumps(self) -> str:
                return json.dumps({"di_token": "tok"})

        class _TimedGarminClient:
            def __init__(self, **_kwargs: Any) -> None:
                self.client = _FakeInner()
                self.get_activity_calls: list[str] = []
                self.get_details_calls: list[str] = []

            def login(self, tokenstore: str | None = None) -> Any:
                return (None, None)

            def get_activities(self, start: int = 0, limit: int = 100, activitytype: str | None = None):
                return rich_summaries[start : start + limit]

            def get_activity(self, activity_id: str) -> dict[str, Any]:
                self.get_activity_calls.append(activity_id)
                return {}

            def get_activity_details(self, activity_id: str) -> dict[str, Any]:
                self.get_details_calls.append(activity_id)
                time.sleep(0.03)
                ts0 = int(now.timestamp() * 1000)
                return {
                    "metricDescriptors": [
                        {"key": "directTimestamp"},
                        {"key": "directSpeed"},
                        {"key": "directHeartRate"},
                        {"key": "directLatitude"},
                        {"key": "directLongitude"},
                        {"key": "directElevation"},
                    ],
                    "activityDetailMetrics": [
                        {"metrics": [ts0, 3.0, 140, 45.1, 6.1, 300]},
                        {"metrics": [ts0 + 1000, 3.1, 145, 45.1001, 6.1001, 302]},
                    ],
                }

        client = _TimedGarminClient()
        svc = GarminImportService(
            storage=store,
            config=cfg,
            client_factory=lambda **kw: client,
        )
        # Connect once via UI flow
        svc.connect("pierre@example.com", "secret-pass")

        stages_seen: list[str] = []

        def _cb(done: int, total: int, stage: str, detail: str) -> None:
            stages_seen.append(stage)

        # First sync: 8 rich activities fetched concurrently with 4 workers
        imported = svc.sync_last_n_days("ath-1", 14, max_workers=4, progress_callback=_cb)
        assert len(imported) == 8
        assert len(client.get_activity_calls) == 0  # 100% skipped because summaries are rich!
        assert len(client.get_details_calls) == 8
        assert svc.last_sync_stats["skipped_get_activity"] == 8
        assert svc.last_sync_stats["workers_used"] == 4
        timings = svc.last_sync_stats["timings_ms"]
        for key in ("auth_ms", "list_ms", "classify_ms", "fetch_ms", "persist_ms", "metrics_ms", "total_ms"):
            assert key in timings
        # 8 * 30ms serial = 240ms; with 4 workers ~60ms (well under 190ms)
        assert timings["fetch_ms"] < 190.0
        for stg in ("auth", "list", "fetch", "persist", "metrics", "done"):
            assert stg in stages_seen

        # Verify all 8 timeseries were persisted in batch
        for aid in imported:
            assert len(store.read_activity_dataset("timeseries", aid)) == 2

        # Second sync with identical summaries: 0 fetches & 0 DB rewrites on metadata state
        client.get_details_calls.clear()
        v_before = store.data_version("activity_metadata_state")
        imported2 = svc.sync_last_n_days("ath-1", 14, max_workers=4)
        assert imported2 == []
        assert client.get_details_calls == []
        assert store.data_version("activity_metadata_state") == v_before
    finally:
        store.close()


def test_shift_left_echarts_call_signatures_valid_across_repo() -> None:
    """Shift-left AST guard: validate every call to core.ui.echarts helpers across core/ & modules/.

    Catches mismatched keyword or positional arguments (e.g. `bar_chart_option(x=..., series=...)`)
    before deployment without needing a browser.
    """
    from core.ui import echarts

    checked_fns = {
        "base_option": inspect.signature(echarts.base_option),
        "line_chart_option": inspect.signature(echarts.line_chart_option),
        "bar_chart_option": inspect.signature(echarts.bar_chart_option),
        "scatter_chart_option": inspect.signature(echarts.scatter_chart_option),
        "build_filtered_sports_histogram_option": inspect.signature(
            echarts.build_filtered_sports_histogram_option
        ),
        "render_echarts": inspect.signature(echarts.render_echarts),
    }

    repo_root = Path(__file__).resolve().parents[1]
    calls_checked = 0
    for folder in (repo_root / "core", repo_root / "modules"):
        for py_file in sorted(folder.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn_name = None
                if isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    fn_name = node.func.attr
                if fn_name not in checked_fns:
                    continue
                if any(isinstance(a, ast.Starred) for a in node.args) or any(
                    kw.arg is None for kw in node.keywords
                ):
                    continue
                pos_placeholders = [object() for _ in node.args]
                kw_placeholders = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
                try:
                    checked_fns[fn_name].bind(*pos_placeholders, **kw_placeholders)
                except TypeError as exc:
                    rel = py_file.relative_to(repo_root)
                    pytest.fail(f"Invalid call to {fn_name}() at {rel}:{node.lineno}: {exc}")
                calls_checked += 1

    assert calls_checked >= 15


def test_telemetry_view_renders_end_to_end_with_real_events(tmp_path: Path) -> None:
    """End-to-end execution of render_telemetry_tab() via Streamlit AppTest catches UI runtime errors."""
    from streamlit.testing.v1 import AppTest

    cfg = _make_config(tmp_path)
    api = create_core_api(cfg, auto_migrate=False, manifests=all_module_manifests())
    try:
        api.telemetry.track("page.activities", "view", category="page_view", module_id="activities")
        api.telemetry.track("activities.open_detail", "click", module_id="activities", duration_ms=14.2)
        api.telemetry.track(
            "garmin.sync", "sync", category="error", module_id="integrations_garmin", status="error"
        )
    finally:
        api.close()

    script = f"""
from pathlib import Path
from core.api import create_core_api
from core.config import Config
from core.pages.telemetry_view import render_telemetry_tab
from modules import all_module_manifests

tmp = Path({str(tmp_path)!r})
cfg = Config(
    strava_client_id=None,
    strava_client_secret=None,
    strava_redirect_uri=None,
    data_dir=tmp,
    encryption_key=None,
    timeseries_dir=tmp / "timeseries",
    raw_strava_dir=tmp / "raw" / "strava",
    laps_dir=tmp / "laps",
    mapbox_token=None,
    metrics_ts_dir=tmp / "metrics_ts",
    speed_profile_dir=tmp / "speed_profil",
    n_cluster=5,
)
api = create_core_api(cfg, auto_migrate=False, manifests=all_module_manifests())
try:
    render_telemetry_tab(api)
finally:
    api.close()
"""
    at = AppTest.from_string(script, default_timeout=15)
    at.run()
    assert not at.exception, f"render_telemetry_tab raised: {at.exception}"

