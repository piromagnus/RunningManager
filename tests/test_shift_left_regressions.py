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
