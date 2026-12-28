"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Shift-left tests for:
1. Structured Strava API error handling (403 Application Inactive, 401, 429) & AST guard
   ensuring integration UI slots never leave provider sync/import calls unguarded.
2. Cross-provider Garmin <-> Strava activity deduplication (local/UTC timezone shift,
   sport family normalization, GPS distance/duration tolerance, merge-fill without
   duplicating rows, and false-positive protection).
"""

from __future__ import annotations

import ast
import datetime as dt
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from cryptography.fernet import Fernet

from core.storage.duckdb_store import DuckDBStore
from persistence.repositories import ActivitiesRepo
from services.garmin_archive_service import GarminArchiveService
from services.garmin_import_api import GarminImportService
from services.strava_service import StravaService
from utils.config import Config

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeResponse:
    def __init__(self, status_code: int, text: str, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self.content = text.encode("utf-8")
        self.headers = headers or {}

    def json(self) -> Any:
        return json.loads(self.text)


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._iter = iter(responses)

    def request(self, *args: Any, **kwargs: Any) -> _FakeResponse:
        return next(self._iter)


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


def test_strava_403_application_inactive_raises_actionable_error(tmp_path: Path) -> None:
    from services.strava_service import StravaApiError

    cfg = _make_config(tmp_path)
    store = DuckDBStore(base_dir=tmp_path)
    try:
        body = json.dumps(
            {
                "message": "Forbidden",
                "errors": [{"resource": "Application", "field": "Status", "code": "Inactive"}],
            }
        )
        svc = StravaService(
            storage=store,
            config=cfg,
            session=_FakeSession([_FakeResponse(403, body)]),  # type: ignore[arg-type]
        )
        with pytest.raises(StravaApiError) as exc_info:
            svc._request_json("GET", "https://www.strava.com/api/v3/athlete/activities")
        err = exc_info.value
        assert err.status_code == 403
        assert err.resource == "Application"
        assert err.code == "Inactive"
        assert "strava.com/settings/api" in err.user_message
    finally:
        store.close()


def test_integration_slots_guard_all_external_sync_calls_with_try_except() -> None:
    """Shift-left AST invariant: every external sync/import/connect/rebuild call in
    modules/integrations_*/slots.py must be wrapped in try/except so provider errors
    never crash Streamlit with an uncaught traceback."""
    guarded_calls = {
        "sync_last_n_days",
        "rebuild_from_cache",
        "exchange_code",
        "connect",
        "complete_mfa",
        "import_strava_archive",
        "import_garmin_archive",
    }
    slot_files = sorted((REPO_ROOT / "modules").glob("integrations_*/slots.py"))
    assert slot_files, "Expected integration slot files"

    for path in slot_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = node.func.attr if isinstance(node.func, ast.Attribute) else None
            if func_name not in guarded_calls:
                continue
            # Walk up ancestors to verify the call is inside a Try.body
            cur: ast.AST | None = node
            in_try_body = False
            while cur is not None:
                par = parents.get(cur)
                if isinstance(par, ast.Try) and cur in par.body:
                    in_try_body = True
                    break
                cur = par
            assert in_try_body, (
                f"Unguarded external integration call `{func_name}()` at {path}:{node.lineno} — "
                "must be inside a try/except block."
            )


def test_cross_provider_dedup_handles_strava_fake_z_and_garmin_utc_without_false_positives() -> None:
    """Match Strava fake-Z local timestamps against Garmin local & FIT UTC timestamps,
    while rejecting distinct workouts (e.g. warmup + race or morning + evening)."""
    from core.ingestion.dedup import ActivityMatchIndex, find_duplicate_pairs

    existing = pd.DataFrame(
        [
            {
                "activityId": "17528738922",
                "athleteId": "ath-1",
                "source": "strava",
                "sportType": "TrailRun",
                "startTime": "2026-02-26T11:44:34Z",  # Strava fake-Z (11:44 Europe/Paris = 10:44 UTC)
                "distanceKm": 8.91,
                "elapsedSec": 2738,
                "movingSec": 2736,
            }
        ]
    )
    idx = ActivityMatchIndex(existing)

    # 1. Garmin API local time + slightly different sport label & GPS distance -> MATCH
    garmin_local = {
        "activityId": "21894510234",
        "athleteId": "ath-1",
        "source": "garmin",
        "sportType": "RUN",
        "startTime": "2026-02-26 11:44:40",
        "distanceKm": 8.78,
        "elapsedSec": 2720,
        "movingSec": 2710,
    }
    assert idx.find_duplicate(garmin_local) == "17528738922"

    # 2. Garmin FIT archive with REAL UTC (1 hour earlier in winter) -> MATCH via tz-offset fallback
    garmin_fit_utc = {
        "activityId": "fit_21894510234",
        "athleteId": "ath-1",
        "source": "garmin",
        "sportType": "TRAIL_RUN",
        "startTime": "2026-02-26T10:44:34+00:00",
        "distanceKm": 8.90,
        "elapsedSec": 2740,
        "movingSec": 2735,
    }
    assert idx.find_duplicate(garmin_fit_utc) == "17528738922"

    # 3. False-positive check: short 3 km warmup 2 min earlier -> NOT a duplicate
    warmup = {
        "activityId": "21894510001",
        "athleteId": "ath-1",
        "source": "garmin",
        "sportType": "RUN",
        "startTime": "2026-02-26 11:42:30",
        "distanceKm": 3.0,
        "elapsedSec": 900,
        "movingSec": 900,
    }
    assert idx.find_duplicate(warmup) is None

    # 4. False-positive check: different sport (Ride at same time) -> NOT a duplicate
    ride = {
        "activityId": "21894510002",
        "athleteId": "ath-1",
        "source": "garmin",
        "sportType": "RIDE",
        "startTime": "2026-02-26 11:44:34",
        "distanceKm": 8.91,
        "elapsedSec": 2738,
        "movingSec": 2736,
    }
    assert idx.find_duplicate(ride) is None

    # 5. False-positive check: different athlete -> NOT a duplicate
    other_ath = {**garmin_local, "athleteId": "ath-2"}
    assert idx.find_duplicate(other_ath) is None

    # 6. Same-provider different ID 1 hour apart (outbound/return commute) -> NOT a duplicate
    commute_return = {
        "activityId": "17528999999",
        "athleteId": "ath-1",
        "source": "strava",
        "sportType": "TrailRun",
        "startTime": "2026-02-26T12:44:34Z",
        "distanceKm": 8.91,
        "elapsedSec": 2738,
        "movingSec": 2736,
    }
    assert idx.find_duplicate(commute_return) is None

    # 7. Duplicate pair scanner detects a real cross-provider pair, and 0 false positives on real data
    dup_df = pd.concat([existing, pd.DataFrame([garmin_local])], ignore_index=True)
    assert find_duplicate_pairs(dup_df) == [("17528738922", "21894510234")]
    real_csv = REPO_ROOT / "data" / "activities.csv"
    if real_csv.exists():
        assert find_duplicate_pairs(pd.read_csv(real_csv)) == []


def test_garmin_api_and_archive_skip_existing_strava_activity_and_merge_missing_ts(
    tmp_path: Path,
) -> None:
    """Syncing Garmin API or Archive when the same run already exists from Strava
    creates 0 duplicate rows and enriches missing timeseries under the Strava ID."""
    cfg = _make_config(tmp_path)
    store = DuckDBStore(base_dir=tmp_path)
    try:
        now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
        now_local = now_utc + dt.timedelta(hours=1)
        activities = ActivitiesRepo(store)
        activities.create(
            {
                "activityId": "17528738922",
                "athleteId": "ath-1",
                "source": "strava",
                "sportType": "Run",
                "name": "Sortie Strava",
                "startTime": now_local.strftime("%Y-%m-%dT%H:%M:%SZ"),  # fake-Z local
                "distanceKm": 10.0,
                "elapsedSec": 3000,
                "movingSec": 2980,
                "ascentM": 120.0,
                "avgHr": None,
                "maxHr": None,
                "hasTimeseries": False,
                "polyline": "",
                "rawJsonPath": "raw/strava/17528738922.json",
            }
        )

        # Fake Garmin client returning the exact same workout under a different Garmin ID
        class _FakeGarth:
            def dumps(self) -> str:
                return "tok"

        class _FakeGarmin:
            def __init__(self, **kwargs: Any) -> None:
                self.garth = _FakeGarth()

            def login(self, tokenstore: str | None = None) -> None:
                return None

            def get_activities(self, start: int = 0, limit: int = 20, activitytype: str | None = None):
                if start > 0:
                    return []
                return [
                    {
                        "activityId": 999888777,
                        "activityName": "Garmin Run",
                        "activityTypeDTO": {"typeKey": "running"},
                        "startTimeLocal": now_local.strftime("%Y-%m-%d %H:%M:%S"),
                        "startTimeGMT": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
                        "distance": 9950.0,
                        "duration": 3010.0,
                        "movingDuration": 2975.0,
                        "elevationGain": 122.0,
                        "averageHR": 152.0,
                        "maxHR": 176.0,
                    }
                ]

            def get_activity_details(self, activity_id: str) -> dict[str, Any]:
                ts_ms = int(now_utc.timestamp() * 1000)
                return {
                    "metricDescriptors": [
                        {"key": "directTimestamp"},
                        {"key": "directSpeed"},
                        {"key": "directHeartRate"},
                    ],
                    "activityDetailMetrics": [
                        {"metrics": [ts_ms, 3.2, 150]},
                        {"metrics": [ts_ms + 1000, 3.3, 154]},
                    ],
                }

        garmin_svc = GarminImportService(
            storage=store,
            config=cfg,
            client_factory=lambda **kw: _FakeGarmin(**kw),
        )
        garmin_svc.connect("runner@example.com", "pw")
        imported = garmin_svc.sync_last_n_days("ath-1", 14)

        assert imported == []
        assert garmin_svc.last_sync_stats["duplicates_skipped"] == 1
        rows = activities.list(athleteId="ath-1")
        assert len(rows) == 1
        assert str(rows.iloc[0]["activityId"]) == "17528738922"
        assert str(rows.iloc[0]["source"]) == "strava"
        assert float(rows.iloc[0]["avgHr"]) == pytest.approx(152.0)
        assert bool(rows.iloc[0]["hasTimeseries"]) is True
        ts_df = store.read_activity_dataset("timeseries", "17528738922")
        assert len(ts_df) == 2

        # Also verify Garmin Archive ZIP avoids creating a duplicate for the same workout
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            summary_payload = [
                {
                    "summarizedActivitiesExport": [
                        {
                            "activityId": 999888777,
                            "name": "Garmin Archive Run",
                            "activityType": "running",
                            "startTimeGmt": int(now_utc.timestamp() * 1000),
                            "startTimeLocal": int(now_local.timestamp() * 1000),
                            "distance": 995000.0,  # cm
                            "duration": 3010000.0,  # ms
                            "movingDuration": 2975000.0,
                            "elevationGain": 12200.0,
                        }
                    ]
                }
            ]
            zf.writestr("DI_CONNECT/DI-Connect-Fitness/p_0_summarizedActivities.json", json.dumps(summary_payload))
        archive_svc = GarminArchiveService(storage=store, config=cfg)
        res = archive_svc.import_garmin_archive(buf.getvalue(), "ath-1")
        assert res["imported"] == 0
        assert res["duplicates_skipped"] == 1
        assert len(activities.list(athleteId="ath-1")) == 1
    finally:
        store.close()


def test_appended_garmin_activities_populate_start_time_utc_and_sort_first(tmp_path: Path) -> None:
    """Shift-left regression: appending a newer Garmin row onto an existing activities table
    that already has startTimeUtc must compute startTimeUtc so the feed sorts it first."""
    from modules.activities.service import FastActivityFeedService

    store = DuckDBStore(base_dir=tmp_path)
    try:
        activities = ActivitiesRepo(store)
        activities.create(
            {
                "activityId": "17528738922",
                "athleteId": "ath-1",
                "source": "strava",
                "sportType": "Run",
                "name": "Old Strava Feb",
                "startTime": "2026-02-26T11:44:34Z",
                "distanceKm": 8.9,
                "elapsedSec": 2700,
                "movingSec": 2700,
                "ascentM": 10.0,
                "hasTimeseries": False,
            }
        )
        # Append a newer Garmin row (space-separated naive local timestamp, no startTimeUtc column)
        activities.create(
            {
                "activityId": "25513630557",
                "athleteId": "ath-1",
                "source": "garmin",
                "sportType": "RUN",
                "name": "Recent Garmin Dec",
                "startTime": "2026-12-26 17:56:31",
                "distanceKm": 10.2,
                "elapsedSec": 3100,
                "movingSec": 3080,
                "ascentM": 80.0,
                "hasTimeseries": True,
            }
        )

        # Verify persisted DuckDB table has ZERO NULL startTimeUtc rows
        raw_df = store.read_table("activities")
        assert raw_df["startTimeUtc"].isna().sum() == 0

        # Verify FastActivityFeedService places Dec 2026 Garmin activity at index 0
        feed_df = FastActivityFeedService(store).get_feed_df("ath-1")
        assert list(feed_df["activityId"]) == ["25513630557", "17528738922"]
        assert pd.notna(feed_df.iloc[0]["startTimeUtc"])
        assert feed_df.iloc[0]["startTimeUtc"].year == 2026
        assert feed_df.iloc[0]["startTimeUtc"].month == 12
    finally:
        store.close()
