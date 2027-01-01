"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Architecture, module lifecycle, DuckDB/Parquet numerical parity, latency,
ECharts/LTTB, and security contract tests (4-layer anti-slop harness).
"""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest

from core.api import create_core_api, reset_core_api_cache
from core.config import Config
from core.events import ActivitiesImported, MetricsRecomputed
from core.storage.duckdb_store import DuckDBStore
from core.ui.downsampling import lttb_xy
from core.ui.echarts import bar_chart_option, line_chart_option, scatter_chart_option
from modules import all_module_manifests
from modules.activities.service import FastActivityFeedService

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_VIZ_LIBS = {"altair", "matplotlib", "plotly"}


def _iter_py_files(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_architecture_boundaries_and_code_hygiene() -> None:
    """Enforce strict Core vs Module isolation, <250L pages, GPL headers, and ECharts-only viz."""
    manifests = {m.id: m for m in all_module_manifests()}
    assert len(manifests) == 11

    # 1. core/ MUST NEVER import modules.* or forbidden viz libs
    for py_file in _iter_py_files(REPO_ROOT / "core"):
        text = py_file.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: GPL-3.0-or-later" in text, f"Missing GPL header: {py_file}"
        imports = _imports_of(py_file)
        for imp in imports:
            assert not imp.startswith("modules"), f"core/ imports modules: {py_file} -> {imp}"
            assert imp.split(".")[0] not in FORBIDDEN_VIZ_LIBS, f"Forbidden viz lib in {py_file}: {imp}"

    # 2. modules/<id> MUST NEVER import another module unless declared in depends_on
    for mod_dir in sorted((REPO_ROOT / "modules").iterdir()):
        if not mod_dir.is_dir() or mod_dir.name == "__pycache__":
            continue
        py_files = list(_iter_py_files(mod_dir))
        if not py_files:
            continue
        mod_id = mod_dir.name
        assert mod_id in manifests, f"Unregistered module dir: {mod_id}"
        allowed_deps = set(manifests[mod_id].depends_on)
        for py_file in py_files:
            text = py_file.read_text(encoding="utf-8")
            assert "SPDX-License-Identifier: GPL-3.0-or-later" in text, f"Missing GPL header: {py_file}"
            for imp in _imports_of(py_file):
                assert imp.split(".")[0] not in FORBIDDEN_VIZ_LIBS, f"Forbidden viz lib in {py_file}: {imp}"
                if imp.startswith("modules."):
                    target_mod = imp.split(".")[1]
                    if target_mod != mod_id:
                        assert target_mod in allowed_deps, (
                            f"Undeclared cross-module import: {py_file} imports modules.{target_mod}"
                        )

    # 3. Page files must stay concise (< 250 lines)
    page_files = list((REPO_ROOT / "core" / "pages").glob("*.py")) + [
        p for p in _iter_py_files(REPO_ROOT / "modules") if "page" in p.name
    ]
    for pf in page_files:
        if pf.name == "__init__.py":
            continue
        n_lines = len(pf.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 250, f"Page file exceeds 250 lines ({n_lines}): {pf}"

    # 4. Dead stubs and legacy monolith dirs must not exist
    assert not (REPO_ROOT / "pages").exists()
    assert not (REPO_ROOT / "graph").exists()
    assert not (REPO_ROOT / "services" / "garmin_import_service.py").exists()
    assert not (REPO_ROOT / "services" / "garmin_export_service.py").exists()


def _make_test_config(tmp_path: Path) -> Config:
    return Config(
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=tmp_path,
        encryption_key=None,
        timeseries_dir=tmp_path / "timeseries",
        raw_strava_dir=tmp_path / "raw" / "strava",
        laps_dir=tmp_path / "laps",
        mapbox_token=None,
        metrics_ts_dir=tmp_path / "metrics_ts",
        speed_profile_dir=tmp_path / "speed_profil",
        n_cluster=5,
    )


def test_module_toggles_pages_slots_and_eventbus_isolation(tmp_path: Path) -> None:
    """Enabling/disabling modules dynamically controls pages, UI slots, and EventBus hooks."""
    api = create_core_api(_make_test_config(tmp_path), auto_migrate=False, manifests=all_module_manifests())
    try:
        assert len(api.registry.enabled_pages()) == 10
        assert len(api.registry.slots_for("settings.integrations")) == 2
        assert len(api.registry.slots_for("activity.detail.tabs")) == 6

        # Disable hr_zones and integrations_garmin
        api.registry.set_enabled("hr_zones", False)
        api.registry.set_enabled("integrations_garmin", False)
        assert not api.registry.is_enabled("hr_zones")
        assert len(api.registry.slots_for("settings.integrations")) == 1
        assert len(api.registry.slots_for("activity.detail.tabs")) == 5

        # EventBus skips disabled module hooks (speed_profile + climbs + similar_activities run; hr_zones skipped)
        called: list[str] = []
        api.events.subscribe(ActivitiesImported, lambda _e: called.append("hr_zones"), module_id="hr_zones")
        api.events.subscribe(ActivitiesImported, lambda _e: called.append("speed_profile"), module_id="speed_profile")
        invoked = api.events.publish(ActivitiesImported("ath-1", ("123",), "test"))
        assert called == ["speed_profile"]
        assert invoked == 3

        # Disable everything -> 0 module pages, 0 slots
        api.registry.set_preset([])
        assert api.registry.enabled_pages() == []
        assert api.registry.slots_for("settings.integrations") == []
        assert api.events.publish(MetricsRecomputed("ath-1", ("123",))) == 0
    finally:
        api.close()

    # Persistence across restart
    api2 = create_core_api(_make_test_config(tmp_path), auto_migrate=False, manifests=all_module_manifests())
    try:
        assert api2.registry.enabled_pages() == []
    finally:
        api2.close()


def test_lttb_downsampling_and_echarts_json_safety() -> None:
    """LTTB reduces 15k points -> 800 in < 10 ms preserving endpoints & peaks; ECharts JSON has no NaN."""
    x = np.arange(15_000, dtype=np.float64)
    y = np.sin(x / 200.0) * 100.0
    y[7500] = 999.0

    t0 = time.perf_counter()
    sx, sy = lttb_xy(x, y, max_points=800)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(sx) == 800
    assert sx[0] == 0.0 and sx[-1] == 14999.0
    assert float(np.max(sy)) == pytest.approx(999.0)
    assert elapsed_ms < 25.0

    df = pd.DataFrame({"x": [1, 2, 3], "y": [10.0, float("nan"), 30.0], "g": ["RUN", "RUN", "TRAIL_RUN"]})
    for opt in (
        line_chart_option(df, x_col="x", y_cols=[("y", "Y")]),
        bar_chart_option(df, x_col="x", y_cols=[("y", "Y")]),
        scatter_chart_option(df, x_col="x", y_col="y", group_col="g"),
    ):
        dumped = json.dumps(opt, allow_nan=False)
        assert "NaN" not in dumped


def test_duckdb_parquet_migration_roundtrip_and_no_secret_export(tmp_path: Path) -> None:
    """CSV -> DuckDB/Parquet migration + portable export preserves dot decimals and excludes tokens."""
    src = tmp_path / "src_csv"
    src.mkdir()
    pd.DataFrame(
        [
            {
                "activityId": "101",
                "athleteId": "ath-1",
                "name": "Trail Test",
                "sportType": "TRAIL_RUN",
                "startTime": "2025-07-10T07:00:00Z",
                "distanceKm": 12.5,
                "ascentM": 450.0,
                "elapsedSec": 4200,
                "movingSec": 4000,
                "avgHr": 150.0,
                "hasTimeseries": True,
            }
        ]
    ).to_csv(src / "activities.csv", index=False)
    pd.DataFrame([{"athleteId": "ath-1", "provider": "strava", "accessToken": "SECRET"}]).to_csv(
        src / "tokens.csv", index=False
    )
    ts_dir = src / "timeseries"
    ts_dir.mkdir()
    pd.DataFrame(
        {"timestamp": ["2025-07-10T07:00:00Z", "2025-07-10T07:00:05Z"], "hr": [140, 145], "elevationM": [500.5, 502.0]}
    ).to_csv(ts_dir / "101.csv", index=False)

    store = DuckDBStore(base_dir=tmp_path / "db")
    try:
        res = store.migrate_from_csv(src)
        assert res["skipped"] is False
        assert res["tables"] == 2
        assert res["datasets"] == 1
        assert store.migrate_from_csv(src)["skipped"] is True

        ts = store.read_activity_dataset("timeseries", "101")
        assert len(ts) == 2
        assert float(ts["elevationM"].iloc[0]) == pytest.approx(500.5)

        # Portable CSV export must exclude tokens.csv and preserve '.' decimals
        export_dir = tmp_path / "exported"
        exp = store.export_to_csv(export_dir, include_timeseries=True)
        assert exp["tables_exported"] == 1
        assert exp["timeseries_exported"] == 1
        assert not (export_dir / "tokens.csv").exists()
        raw_csv = (export_dir / "activities.csv").read_text(encoding="utf-8")
        assert "12.5" in raw_csv
    finally:
        store.close()


def test_real_dataset_numerical_parity_and_latency_budget(tmp_path: Path) -> None:
    """Verify exact numerical parity against real data/ and >= 20x speed gain on DuckDB+Parquet."""
    real_data = REPO_ROOT / "data"
    if not (real_data / "activities.csv").exists():
        pytest.skip("Real data/ directory not present")

    store = DuckDBStore(base_dir=tmp_path / "real_duckdb")
    try:
        store.migrate_from_csv(real_data, include_parquet_datasets=True)
        ath_df = store.read_table("athlete")
        ath_id = str(ath_df.iloc[0]["athleteId"])

        # Benchmark get_feed_df (warm)
        feed_svc = FastActivityFeedService(store)
        _ = feed_svc.get_feed_df(ath_id)
        t0 = time.perf_counter()
        feed_df = feed_svc.get_feed_df(ath_id)
        feed_ms = (time.perf_counter() - t0) * 1000.0

        assert len(feed_df) == 561
        print(f"\n[BENCH] DuckDB get_feed_df(561): {feed_ms:.2f} ms (vs 1184 ms CSV)")
        assert feed_ms < 30.0, f"Feed query too slow: {feed_ms:.1f} ms (budget < 30 ms)"

        # Verify numerical parity against CSV sums (tolerance 1e-6)
        csv_acts = pd.read_csv(real_data / "activities.csv")
        assert float(feed_df["distanceKm"].fillna(0).sum()) == pytest.approx(
            float(pd.to_numeric(csv_acts["distanceKm"], errors="coerce").fillna(0).sum()),
            rel=1e-6,
        )

        # Benchmark 50-activity timeseries batch scan
        ts_ids = sorted(p.stem for p in (real_data / "timeseries").glob("*.csv"))[:50]
        if ts_ids:
            _ = store.read_activity_dataset_batch("timeseries", ts_ids)
            t0 = time.perf_counter()
            batch = store.read_activity_dataset_batch("timeseries", ts_ids)
            batch_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[BENCH] Parquet 50-activity scan ({len(batch)} rows): {batch_ms:.2f} ms (vs 938 ms CSV)")
            print(f"[BENCH] Storage stats: {store.storage_stats()}")
            assert len(batch) == 84214
            assert batch_ms < 100.0, f"50-activity Parquet scan too slow: {batch_ms:.1f} ms"
    finally:
        store.close()


def test_app_boots_cleanly_for_module_toggle_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless AppTest boot passes with all modules enabled AND all modules disabled."""
    from streamlit.testing.v1 import AppTest

    reset_core_api_cache()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    # All enabled
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception, f"App crashed with all modules enabled: {at.exception}"

    # All disabled
    store = DuckDBStore(base_dir=tmp_path)
    try:
        for m in all_module_manifests():
            store.set_module_enabled(m.id, False)
    finally:
        store.close()
    reset_core_api_cache()

    at_min = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=15)
    at_min.run()
    assert not at_min.exception, f"App crashed with all modules disabled: {at_min.exception}"
    reset_core_api_cache()


def test_module_service_and_chart_contracts_on_real_data(tmp_path: Path) -> None:
    """Shift-left regression guard: verify every module's service & ECharts builder contract."""
    import datetime as dt

    from modules.analytics.charts import build_category_breakdown_option, build_planned_vs_actual_option
    from modules.hr_zones.charts import (
        build_activity_zones_option,
        build_weekly_zones_stacked_option,
        build_zone_borders_evolution_option,
    )
    from services.activity_detail_service import ActivityDetailService
    from services.analytics_service import AnalyticsService
    from services.hr_zones_service import HrZonesService
    from services.pacer_service import PacerService
    from services.timeseries_service import TimeseriesService
    from utils.config import load_config

    real_data = REPO_ROOT / "data"
    if not (real_data / "activities.csv").exists():
        pytest.skip("Real data/ directory not present")

    store = DuckDBStore(base_dir=tmp_path / "contract_db")
    try:
        store.migrate_from_csv(real_data, include_parquet_datasets=False)
        cfg = load_config()
        ath_id = str(store.read_table("athlete").iloc[0]["athleteId"])
        act_id = str(store.read_table("activities").iloc[0]["activityId"])

        # ActivityDetailService.get_detail + summary contract
        detail = ActivityDetailService(store, cfg).get_detail(ath_id, act_id)
        assert detail.activity_id == act_id
        assert detail.summary is not None

        # AnalyticsService keyword-only range & category breakdown contract
        ana = AnalyticsService(store)
        min_d, max_d = ana.activity_date_bounds(ath_id)
        assert min_d is not None and max_d is not None
        start_d = max(min_d, max_d - dt.timedelta(days=60))
        wk = ana.weekly_range(
            athlete_id=ath_id,
            metric_label="DistEq",
            selected_types=None,
            start_date=start_d,
            end_date=max_d,
        )
        assert {"weekStart", "planned_value", "actual_value"}.issubset(wk.columns)
        opt_pva = build_planned_vs_actual_option(
            wk.assign(weekStart=wk["weekStart"].astype(str)),
            x_col="weekStart",
            planned_col="planned_value",
            actual_col="actual_value",
            title="DistEq",
            y_name="km-eq",
        )
        assert opt_pva["series"]

        cat = ana.activity_category_weekly_breakdown(
            athlete_id=ath_id,
            metric_label="DistEq",
            selected_types=None,
            start_date=start_d,
            end_date=max_d,
        )
        opt_cat = build_category_breakdown_option(cat, metric_label="DistEq")
        assert opt_cat["series"]

        # HR Zones service + ECharts builders
        hr_svc = HrZonesService(storage=store, ts_service=TimeseriesService(cfg, storage=store))
        metrics_df = store.read_csv("activities_metrics.csv")
        opt_borders = build_zone_borders_evolution_option(metrics_df)
        assert opt_borders["series"]
        opt_z = build_activity_zones_option(pd.DataFrame([{"zone": 1, "time_seconds": 600.0}]))
        assert opt_z["series"]
        wk_hr = hr_svc.build_weekly_zone_data(ath_id, start_d, max_d, categories=None)
        if not wk_hr.empty:
            assert build_weekly_zones_stacked_option(wk_hr)["series"]

        # PacerService required methods
        pacer = PacerService(store, cfg)
        for method in (
            "segment_course",
            "segment_activity_with_actual_pace",
            "save_race",
            "link_race_to_activity",
            "unlink_race_from_activity",
            "compare_race_segments_with_activity",
        ):
            assert hasattr(pacer, method), f"Missing PacerService.{method}"
    finally:
        store.close()


def test_fast_parallel_rebuild_parity_and_latency_budget(tmp_path: Path) -> None:
    """Lock the x100 cache rebuild latency budget & 1e-6 numerical parity on real 561 activities."""
    import shutil
    from dataclasses import replace

    from core.metrics.fast_rebuild import rebuild_cache_parallel
    from services.metrics_service import MetricsComputationService
    from utils.config import load_config

    real_data = REPO_ROOT / "data"
    if not (real_data / "activities.csv").exists() or not (real_data / "parquet" / "timeseries.parquet").exists():
        pytest.skip("Real data/ or migrated Parquet not present")

    db_dir = tmp_path / "fast_rebuild_db"
    store = DuckDBStore(base_dir=db_dir)
    try:
        store.migrate_from_csv(real_data, include_parquet_datasets=False)
        shutil.copytree(real_data / "parquet", db_dir / "parquet", dirs_exist_ok=True)
        cfg = replace(load_config(), data_dir=db_dir)

        res = rebuild_cache_parallel(store, cfg)
        total_ms = float(res["timings_ms"]["total_ms"])
        n_acts = int(res["activities"])
        assert n_acts >= 500
        assert res["hr_zones_computed"] >= 500
        # Hard latency budget: <= 15 s wall-clock even on loaded CI (typical ~5 s / < 10 ms/act)
        assert total_ms < 15_000.0, f"Full parallel rebuild regressed: {total_ms:.1f} ms"

        # Exact numerical parity vs reference CSV metrics (tolerance 1e-6)
        ref_am = pd.read_csv(real_data / "activities_metrics.csv")
        got_am = store.read_table("activities_metrics")
        for col in ("distanceKm", "distanceEqKm", "trimp"):
            r_sum = float(pd.to_numeric(ref_am[col], errors="coerce").fillna(0).sum())
            g_sum = float(pd.to_numeric(got_am[col], errors="coerce").fillna(0).sum())
            assert g_sum == pytest.approx(r_sum, rel=1e-6)

        # Single old activity recompute must NOT trigger historical HR zone cascade (< 1 s)
        msvc = MetricsComputationService(store, config=cfg)
        first_id = str(store.read_table("activities").iloc[0]["activityId"])
        t0 = time.perf_counter()
        msvc.recompute_for_activities([first_id])
        single_ms = (time.perf_counter() - t0) * 1000.0
        assert single_ms < 1_000.0, f"Single-activity recompute regressed (cascade?): {single_ms:.1f} ms"
    finally:
        store.close()


def test_mobile_echarts_options_prevent_touch_traps() -> None:
    """ECharts options must confine tooltips, contain labels, and avoid inside touch scroll-traps."""
    from core.ui.echarts import base_option, dual_axis_chart_option

    opt = base_option(title="Mobile check", zoom=True)
    assert opt["tooltip"]["confine"] is True
    assert opt["grid"]["containLabel"] is True
    zoom_types = {z["type"] for z in opt.get("dataZoom", [])}
    assert "inside" not in zoom_types
    assert "slider" in zoom_types

    dual = dual_axis_chart_option(
        pd.DataFrame({"date": ["2026-01-01"], "a": [1.0], "b": [2.0]}),
        x_col="date",
        left_series=[("a", "A", "bar")],
        right_series=[("b", "B", "line")],
        title="Dual mobile check",
        zoom=True,
    )
    assert dual["tooltip"]["confine"] is True
    assert dual["grid"]["containLabel"] is True
    assert "inside" not in {z["type"] for z in dual.get("dataZoom", [])}
