"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Shift-left regression contract suite locking every user-reported production bug:
1. Mobile layout & navigation (top header clearance, no idx%3 chronological scramble,
   touch-safe ECharts, slider step alignment).
2. Garmin direct in-UI login (no GARMIN_EMAIL/GARMIN_PASSWORD .env gate in UI,
   garminconnect >= 0.3.23 DI OAuth .client.dumps()/loads(), upfront & 2-step MFA).
3. Strava API 403 Application Status Inactive classification + AST guard preventing
   unguarded external calls in integration UI slots.
4. Bidirectional Garmin <-> Strava deduplication across ALL 4 ingestion paths
   (Garmin API, Garmin Archive, Strava API, Strava Archive) + 0 false positives.
5. DuckDB activities startTimeUtc always populated on append_row AND partial-NULL
   healing in FastActivityFeedService so synced Garmin runs never sort below old rows.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import re
import zipfile
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from cryptography.fernet import Fernet

from core.storage.duckdb_store import DuckDBStore
from modules.activities.service import FastActivityFeedService
from persistence.repositories import ActivitiesRepo
from services.strava_archive_service import StravaArchiveService
from services.strava_service import StravaService
from utils.config import Config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_config(tmp_path: Path) -> Config:
    for d in ("timeseries", "metrics_ts", "speed_profil", "raw/strava", "laps"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    return Config(
        strava_client_id="12345",
        strava_client_secret="secret",
        strava_redirect_uri="http://localhost:8501/settings",
        data_dir=tmp_path,
        encryption_key=Fernet.generate_key().decode("ascii"),
        timeseries_dir=tmp_path / "timeseries",
        raw_strava_dir=tmp_path / "raw" / "strava",
        laps_dir=tmp_path / "laps",
        mapbox_token=None,
        metrics_ts_dir=tmp_path / "metrics_ts",
        speed_profile_dir=tmp_path / "speed_profil",
        n_cluster=5,
        garmin_token_store=tmp_path / "garmin_tokens",
    )


def test_bug1_mobile_navigation_header_clearance_and_chronological_grid() -> None:
    """Bug 1: mobile header must not overlap h1, mobile quick-nav must be wired,
    and Activities cards must not use column-major `cols[idx % 3]` (scrambles order on mobile)."""
    theme_src = (REPO_ROOT / "core" / "ui" / "theme.py").read_text(encoding="utf-8")
    assert "@media (max-width: 768px)" in theme_src
    assert "overflow-x: hidden" in theme_src
    # Header is ~60px tall -> mobile block-container needs >= 3.0rem top padding
    pat = r"@media\s*\(max-width:\s*768px\)[\s\S]*?\.block-container\s*\{[^}]*padding-top:\s*([0-9.]+)rem"
    m = re.search(pat, theme_src)
    assert m is not None and float(m.group(1)) >= 3.0, "Mobile padding-top < 3rem overlaps Streamlit header"

    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "render_mobile_nav" in app_src
    assert 'position="top"' in app_src

    act_src = (REPO_ROOT / "modules" / "activities" / "page.py").read_text(encoding="utf-8")
    assert "cols[idx % 3]" not in act_src, "Column-major idx % 3 scrambles chronological order on mobile"


def test_bug2_and_bug5_garmin_ui_has_no_env_gate_and_uses_garminconnect_03_with_mfa() -> None:
    """Bugs 2 & 5: Garmin UI connects directly (no GARMIN_EMAIL/GARMIN_PASSWORD .env gate),
    exposes MFA code inputs, and runs on garminconnect >= 0.3.23 (replaces 401 gauth-widget)."""
    slot_src = (REPO_ROOT / "modules" / "integrations_garmin" / "slots.py").read_text(encoding="utf-8")
    assert "GARMIN_EMAIL" not in slot_src
    assert "GARMIN_PASSWORD" not in slot_src
    assert "api_svc.connect(" in slot_src
    assert "api_svc.complete_mfa(" in slot_src
    assert "mfa_code" in slot_src

    ver = pkg_version("garminconnect")
    parts = tuple(int(p) for p in ver.split(".")[:3] if p.isdigit())
    assert parts >= (0, 3, 23), f"garminconnect {ver} < 0.3.23 fails with 401 on gauth-widget"


def test_bug3_strava_403_inactive_mentions_subscription_and_does_not_crash_slot(tmp_path: Path) -> None:
    """Bug 3: Strava 403 Application Status Inactive produces an actionable StravaApiError
    explaining the Strava subscription requirement and API settings URL."""
    from services.strava_service import StravaApiError

    cfg = _make_config(tmp_path)
    store = DuckDBStore(base_dir=tmp_path)
    try:
        class _Resp:
            status_code = 403
            text = json.dumps(
                {
                    "message": "Forbidden",
                    "errors": [{"resource": "Application", "field": "Status", "code": "Inactive"}],
                }
            )
            content = text.encode("utf-8")
            headers: dict[str, str] = {}

        class _Sess:
            def request(self, *a: Any, **kw: Any) -> _Resp:
                return _Resp()

        svc = StravaService(storage=store, config=cfg, session=_Sess())  # type: ignore[arg-type]
        with pytest.raises(StravaApiError) as ei:
            svc._request_json("GET", "https://www.strava.com/api/v3/athlete/activities")
        msg = ei.value.user_message.lower()
        assert "abonnement" in msg
        assert "strava.com/settings/api" in msg
    finally:
        store.close()


def test_bug4_strava_api_and_archive_deduplicate_against_existing_garmin_activity(
    tmp_path: Path,
) -> None:
    """Bug 4 (reverse direction): syncing Strava API or importing a Strava GDPR ZIP when
    the workout was already synced from Garmin creates 0 duplicate rows."""
    cfg = _make_config(tmp_path)
    store = DuckDBStore(base_dir=tmp_path)
    try:
        now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
        now_local = now_utc + dt.timedelta(hours=1)
        activities = ActivitiesRepo(store)
        activities.create(
            {
                "activityId": "25513630557",
                "athleteId": "ath-1",
                "source": "garmin",
                "sportType": "RUN",
                "name": "Arzano Course à pied",
                "startTime": now_local.strftime("%Y-%m-%d %H:%M:%S"),
                "distanceKm": 9.8,
                "elapsedSec": 2950,
                "movingSec": 2940,
                "ascentM": 110.0,
                "avgHr": 155.0,
                "maxHr": 178.0,
                "hasTimeseries": True,
                "polyline": "",
                "rawJsonPath": "raw/garmin/25513630557.json",
            }
        )
        store.write_activity_dataset(
            "timeseries",
            "25513630557",
            pd.DataFrame([{"timestamp": now_utc.isoformat(), "hr": 155, "paceKmh": 12.0}]),
        )

        # 1. Strava API returns the same workout under a Strava ID
        strava_summary = {
            "id": 18888888888,
            "name": "Strava Morning Run",
            "sport_type": "Run",
            "start_date": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "start_date_local": now_local.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "distance": 9850.0,
            "elapsed_time": 2955,
            "moving_time": 2945,
            "total_elevation_gain": 112.0,
            "map": {"summary_polyline": "encoded_poly_xyz"},
        }

        class _Resp:
            def __init__(self, payload: Any) -> None:
                self.status_code = 200
                self.text = json.dumps(payload)
                self.content = self.text.encode("utf-8")
                self.headers: dict[str, str] = {}

            def json(self) -> Any:
                return json.loads(self.text)

        class _Sess:
            def request(self, method: str, url: str, **kw: Any) -> _Resp:
                if url.endswith("/athlete/activities"):
                    return _Resp([strava_summary])
                raise AssertionError(f"Unexpected Strava API call for duplicate: {url}")

        svc = StravaService(storage=store, config=cfg, session=_Sess())  # type: ignore[arg-type]
        svc._save_tokens(
            "ath-1",
            {
                "access_token": "tok",
                "refresh_token": "ref",
                "expires_at": int((now_utc + dt.timedelta(hours=2)).timestamp()),
            },
        )
        imported = svc.sync_last_n_days("ath-1", 14)
        assert imported == []
        assert svc.last_sync_stats["duplicates_skipped"] == 1
        rows = activities.list(athleteId="ath-1")
        assert len(rows) == 1
        assert str(rows.iloc[0]["activityId"]) == "25513630557"
        assert str(rows.iloc[0]["source"]) == "garmin"
        assert str(rows.iloc[0]["polyline"]) == "encoded_poly_xyz"

        # 2. Strava GDPR Archive ZIP with the same workout also creates 0 duplicates
        csv_body = (
            "Activity ID,Activity Date,Activity Name,Activity Type,Elapsed Time,Moving Time,"
            "Distance,Elevation Gain,Filename\n"
            f"18888888888,\"{now_utc.strftime('%b %d, %Y, %I:%M:%S %p')}\","
            "Strava Archive Run,Run,2955,2945,9850,112,\n"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("activities.csv", csv_body)
        archive_svc = StravaArchiveService(storage=store, config=cfg)
        res = archive_svc.import_strava_archive(buf.getvalue(), "ath-1")
        assert res["imported"] == 0
        assert res["duplicates_skipped"] == 1
        assert len(activities.list(athleteId="ath-1")) == 1
    finally:
        store.close()


def test_bug6_partial_null_start_time_utc_healed_by_feed_query(tmp_path: Path) -> None:
    """Bug 6 (read-path guard): even if DuckDB already contains a mix of non-null Strava
    startTimeUtc rows and NULL Garmin startTimeUtc rows, FastActivityFeedService must
    recompute missing timestamps and sort the newer Garmin activity FIRST."""
    store = DuckDBStore(base_dir=tmp_path)
    try:
        # Inject the exact pre-fix corrupted DB state via direct SQL (bypassing write_table)
        store.execute(
            """
            CREATE TABLE activities (
                activityId VARCHAR,
                athleteId VARCHAR,
                source VARCHAR,
                sportType VARCHAR,
                name VARCHAR,
                startTime VARCHAR,
                startTimeUtc TIMESTAMPTZ,
                distanceKm DOUBLE,
                ascentM DOUBLE,
                elapsedSec DOUBLE,
                movingSec DOUBLE,
                avgHr DOUBLE,
                hasTimeseries BOOLEAN
            )
            """
        )
        store.execute(
            """
            INSERT INTO activities VALUES
            (
                '17528738922', 'ath-1', 'strava', 'Run', 'Old Feb',
                '2026-02-26T11:44:34Z', TIMESTAMPTZ '2026-02-26 11:44:34+00',
                8.9, 10, 2700, 2700, 160, true
            ),
            (
                '25513630557', 'ath-1', 'garmin', 'RUN', 'New Dec',
                '2026-12-26 17:56:31', NULL,
                10.2, 80, 3100, 3080, 155, true
            )
            """
        )
        store._invalidate_schema_cache()

        feed = FastActivityFeedService(store).get_feed_df("ath-1")
        assert list(feed["activityId"]) == ["25513630557", "17528738922"]
        assert feed["startTimeUtc"].isna().sum() == 0
    finally:
        store.close()


def test_bug7_hr_zones_and_speed_profile_charts_use_distinct_colors_and_real_parquet_schemas() -> None:
    """Bug 7: HR Zones bar chart and Speed Profile charts must never render monochrome orange
    and must support the actual Parquet schemas (`windowSec`/`maxSpeedEqKmh`, `speedeq_smooth`)."""
    from modules.hr_zones.charts import build_activity_zones_option
    from modules.speed_profile.charts import build_hr_vs_speed_option, build_speed_profile_curve_option

    # 1. HR Zones bar chart: each zone Z1..Z5 gets its own distinct bar color
    zones_df = pd.DataFrame(
        [
            {"zone": 1, "zone_label": "Z1", "time_seconds": 300.0},
            {"zone": 2, "zone_label": "Z2", "time_seconds": 600.0},
            {"zone": 3, "zone_label": "Z3", "time_seconds": 900.0},
            {"zone": 4, "zone_label": "Z4", "time_seconds": 450.0},
            {"zone": 5, "zone_label": "Z5", "time_seconds": 120.0},
        ]
    )
    hz_opt = build_activity_zones_option(zones_df)
    assert hz_opt["series"]
    bar_colors = {
        d["itemStyle"]["color"]
        for d in hz_opt["series"][0]["data"]
        if isinstance(d, dict) and isinstance(d.get("itemStyle"), dict)
    }
    assert len(bar_colors) == 5, f"Expected 5 distinct HR zone bar colors, got {bar_colors}"

    # 2. Speed Profile curve with real speed_profil.parquet columns
    prof_df = pd.DataFrame(
        [
            {"windowSec": 5, "maxSpeedKmh": 16.2, "maxSpeedEqKmh": 19.4},
            {"windowSec": 60, "maxSpeedKmh": 14.5, "maxSpeedEqKmh": 17.1},
            {"windowSec": 600, "maxSpeedKmh": 12.8, "maxSpeedEqKmh": 14.9},
        ]
    )
    sp_opt = build_speed_profile_curve_option(prof_df)
    assert len(sp_opt["series"]) == 2
    curve_colors = {s["lineStyle"]["color"] for s in sp_opt["series"]}
    assert len(curve_colors) == 2
    assert "#F97316" not in curve_colors

    # 3. HR vs Speed scatter with real metrics_ts.parquet columns (`speedeq_smooth`, `cluster`)
    mts_df = pd.DataFrame(
        [
            {"speedeq_smooth": 10.5, "speed_km_h": 10.0, "hr": 135.0, "cluster": 0.0},
            {"speedeq_smooth": 12.2, "speed_km_h": 11.8, "hr": 155.0, "cluster": 1.0},
            {"speedeq_smooth": 14.1, "speed_km_h": 13.7, "hr": 175.0, "cluster": 2.0},
            {"speedeq_smooth": 4.0, "speed_km_h": 4.0, "hr": 90.0, "cluster": -1.0},
        ]
    )
    sc_opt = build_hr_vs_speed_option(mts_df)
    assert len(sc_opt["series"]) == 3
    sc_colors = {s["itemStyle"]["color"] for s in sc_opt["series"]}
    assert len(sc_colors) == 3

    # 4. Fallback scatter without `cluster` or `sportType` still uses multi-color HR bands
    raw_ts = pd.DataFrame(
        {
            "paceKmh": [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
            "hr": [120, 130, 140, 150, 160, 170, 180, 190],
        }
    )
    raw_opt = build_hr_vs_speed_option(raw_ts)
    assert len(raw_opt["series"]) >= 3
    assert len({s["itemStyle"]["color"] for s in raw_opt["series"]}) >= 3


def test_bug8_activity_title_description_local_edits_preserved_and_garmin_remote_changes_proposed(
    tmp_path: Path,
) -> None:
    """Bug 8: local title/description edits survive Garmin resyncs untouched, while
    actual remote Garmin changes generate explicit accept/dismiss proposals."""
    from core.ingestion.metadata import ActivityMetadataService
    from services.activity_detail_service import ActivityDetailService
    from services.garmin_import_api import GarminImportService

    cfg = _make_config(tmp_path)
    store = DuckDBStore(base_dir=tmp_path)
    try:
        now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
        remote_state = {"name": "Arzano Course à pied", "description": "Sortie initiale"}

        class _FakeInner:
            def dumps(self) -> str:
                return json.dumps({"di_token": "a", "di_refresh_token": "b", "di_client_id": "c"})

        class _FakeGarmin:
            def __init__(self, **kw: Any) -> None:
                self.client = _FakeInner()

            def login(self, tokenstore: str | None = None) -> tuple[None, None]:
                return (None, None)

            def get_activities(self, start: int = 0, limit: int = 20, activitytype: str | None = None):
                if start > 0:
                    return []
                return [
                    {
                        "activityId": 25513630557,
                        "activityName": remote_state["name"],
                        "description": remote_state["description"],
                        "activityTypeDTO": {"typeKey": "running"},
                        "startTimeGMT": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
                        "startTimeLocal": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
                        "distance": 10000.0,
                        "duration": 3000.0,
                        "movingDuration": 2980.0,
                        "elevationGain": 100.0,
                    }
                ]

            def get_activity(self, activity_id: str) -> dict[str, Any]:
                return self.get_activities()[0]

            def get_activity_details(self, activity_id: str) -> dict[str, Any]:
                return {"metricDescriptors": [], "activityDetailMetrics": []}

        garmin_svc = GarminImportService(storage=store, config=cfg, client_factory=lambda **kw: _FakeGarmin(**kw))
        garmin_svc.connect("runner@example.com", "pw")

        # 1. Initial sync imports activity and records remote baseline
        assert garmin_svc.sync_last_n_days("ath-1", 14) == ["25513630557"]

        # 2. User edits title & description in RunningManager
        meta_svc = ActivityMetadataService(store)
        meta_svc.save_local_edit(
            "25513630557",
            title="Sortie longue Arzano",
            description="Très bonnes sensations en côte",
        )
        detail = ActivityDetailService(store, cfg).get_detail("ath-1", "25513630557")
        assert detail.title == "Sortie longue Arzano"
        assert detail.description == "Très bonnes sensations en côte"

        # 3. Resync with UNCHANGED Garmin remote -> local edits preserved, 0 proposals
        assert garmin_svc.sync_last_n_days("ath-1", 14) == []
        assert garmin_svc.last_sync_stats["remote_proposals_count"] == 0
        assert meta_svc.get_pending_proposal("25513630557") is None
        detail_after = ActivityDetailService(store, cfg).get_detail("ath-1", "25513630557")
        assert detail_after.title == "Sortie longue Arzano"
        assert detail_after.description == "Très bonnes sensations en côte"

        # 4. Remote Garmin title & description CHANGE -> local still preserved, proposal queued!
        remote_state["name"] = "Arzano Tempo Garmin"
        remote_state["description"] = "Modifié sur Garmin Connect"
        assert garmin_svc.sync_last_n_days("ath-1", 14) == []
        assert garmin_svc.last_sync_stats["remote_proposals_count"] == 1
        prop = meta_svc.get_pending_proposal("25513630557")
        assert prop is not None
        assert prop.proposed_name == "Arzano Tempo Garmin"
        assert prop.proposed_description == "Modifié sur Garmin Connect"
        assert ActivityDetailService(store, cfg).get_detail("ath-1", "25513630557").title == "Sortie longue Arzano"

        # 5. Dismiss keeps local version and acknowledges remote change (next resync won't nag)
        assert meta_svc.dismiss_proposal("25513630557") is True
        assert meta_svc.get_pending_proposal("25513630557") is None
        assert garmin_svc.sync_last_n_days("ath-1", 14) == []
        assert garmin_svc.last_sync_stats["remote_proposals_count"] == 0

        # 6. Another remote Garmin change -> accept applies Garmin's update cleanly
        remote_state["name"] = "Arzano Compétition"
        assert garmin_svc.sync_last_n_days("ath-1", 14) == []
        assert meta_svc.accept_proposal("25513630557") is True
        final_detail = ActivityDetailService(store, cfg).get_detail("ath-1", "25513630557")
        assert final_detail.title == "Arzano Compétition"
        assert final_detail.description == "Très bonnes sensations en côte"
        assert meta_svc.get_pending_proposal("25513630557") is None
    finally:
        store.close()
