"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Unit and integration tests for the official Garmin Connect Personal API integration.
"""

from __future__ import annotations

import base64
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
from services.garmin_personal_api import (
    DEFAULT_DISABLED_ENDPOINTS,
    ENDPOINT_CATALOG,
    PERSONAL_API_TOKEN_PATH,
    GarminPersonalApiClient,
    GarminPersonalApiError,
    GarminPersonalHttpError,
    GarminPersonalImportService,
    _build_daily_wellness_rows,
    decode_jwt_expiration,
    extract_timeseries_from_activity_zip,
    iter_date_chunks,
    parse_retry_after_seconds,
    validate_personal_api_key,
)
from utils.config import Config


def _make_fake_jwt(exp: float) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).rstrip(b"=").decode()
    payload = base64.urlsafe_b64encode(json.dumps({"sub": "user-1", "exp": int(exp)}).encode()).rstrip(b"=").decode()
    return f"{header}.{payload}.sig"


def _make_sample_gpx_zip() -> bytes:
    gpx = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="Garmin"
  xmlns="http://www.topografix.com/GPX/1/1"
  xmlns:gpxtpx="http://www.garmin.com/xmlschemas/TrackPointExtension/v1">
  <trk><name>Trail</name><trkseg>
    <trkpt lat="45.1000" lon="6.1000"><ele>1000.0</ele><time>2026-10-20T08:00:00Z</time>
      <extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>140</gpxtpx:hr><gpxtpx:cad>84</gpxtpx:cad></gpxtpx:TrackPointExtension></extensions>
    </trkpt>
    <trkpt lat="45.1010" lon="6.1010"><ele>1015.5</ele><time>2026-10-20T08:00:30Z</time>
      <extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>152</gpxtpx:hr><gpxtpx:cad>86</gpxtpx:cad></gpxtpx:TrackPointExtension></extensions>
    </trkpt>
    <trkpt lat="45.1020" lon="6.1020"><ele>1030.0</ele><time>2026-10-20T08:01:00Z</time>
      <extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>158</gpxtpx:hr><gpxtpx:cad>88</gpxtpx:cad></gpxtpx:TrackPointExtension></extensions>
    </trkpt>
  </trkseg></trk>
</gpx>
""".encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("9001001_ACTIVITY.gpx", gpx)
    return buf.getvalue()


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any = None,
        text: str = "",
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json = json_data
        self.headers = headers or {}
        if content is not None:
            self.content = content
            self.text = text
        elif json_data is not None:
            serialized = json.dumps(json_data)
            self.text = serialized
            self.content = serialized.encode("utf-8")
        else:
            self.text = text
            self.content = text.encode("utf-8")

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        if self._json is not None:
            return self._json
        return json.loads(self.text)


class _RoutingSession:
    """In-memory HTTP router simulating Garmin Connect Personal API."""

    def __init__(self, *, now: float = 1_800_000_000.0) -> None:
        self.now = now
        self.post_calls: list[tuple[str, dict[str, Any]]] = []
        self.get_calls: list[tuple[str, dict[str, Any] | None, dict[str, Any]]] = []
        self.fail_first_get_status: int | None = None
        self.fail_first_get_headers: dict[str, str] = {}
        self.gpx_zip = _make_sample_gpx_zip()
        self._token_counter = 0

    def close(self) -> None:
        pass

    def post(self, url: str, headers: dict[str, Any] | None = None, timeout: float = 30.0) -> _FakeResponse:
        self.post_calls.append((url, dict(headers or {})))
        auth = (headers or {}).get("Authorization", "")
        if not auth.startswith("ApiKey ") or "bad-key" in auth:
            return _FakeResponse(status_code=401, text="Unauthorized")
        self._token_counter += 1
        return _FakeResponse(status_code=200, text=_make_fake_jwt(self.now + 86_400))

    def get(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> _FakeResponse:
        self.get_calls.append((url, dict(params) if params else None, dict(headers or {})))
        if self.fail_first_get_status is not None:
            code = self.fail_first_get_status
            hdrs = self.fail_first_get_headers
            self.fail_first_get_status = None
            self.fail_first_get_headers = {}
            return _FakeResponse(status_code=code, text="Transient", headers=hdrs)

        path = url.split(".garmin.com", 1)[-1].split(".garmin.cn", 1)[-1]
        if path == "/userprofile-service/userprofile/settings":
            return _FakeResponse(json_data={"displayName": "Pierre Trail", "measurementSystem": "metric"})
        if path == "/biometric-service/heartRateZones/v2":
            return _FakeResponse(json_data=[{"sport": "RUNNING", "zone1Floor": 110, "zone5Floor": 176}])
        if path == "/activity-service/activity/activityTypes/simple":
            return _FakeResponse(json_data=[{"typeKey": "running"}, {"typeKey": "trail_running"}])
        if path == "/activitylist-service/activities/search/activities":
            return _FakeResponse(
                json_data=[
                    {
                        "activityId": 9001001,
                        "activityName": "Sortie Crêtes",
                        "description": "Trail test Personal API",
                        "activityTypeDTO": {"typeKey": "trail_running"},
                        "startTimeGMT": "2026-10-20T08:00:00Z",
                        "startTimeLocal": "2026-10-20T10:00:00",
                        "distance": 14500,
                        "duration": 5400,
                        "movingDuration": 5200,
                        "elevationGain": 650,
                        "averageHR": 148,
                        "maxHR": 177,
                    },
                    {
                        "activityId": 9001002,
                        "activityName": "Doublon Strava",
                        "activityTypeDTO": {"typeKey": "running"},
                        "startTimeGMT": "2026-10-19T07:00:00Z",
                        "startTimeLocal": "2026-10-19T09:00:00",
                        "distance": 10000,
                        "duration": 3000,
                        "elevationGain": 120,
                        "averageHR": 142,
                        "maxHR": 165,
                    },
                ]
            )
        if path.startswith("/activity-service/activity/") and path.endswith("/workouts"):
            return _FakeResponse(json_data=[{"workoutName": "Seuil 3x10min"}])
        if path.startswith("/activity-service/activity/"):
            aid = int(path.rsplit("/", 1)[-1])
            return _FakeResponse(
                json_data={
                    "activityId": aid,
                    "activityName": "Sortie Crêtes",
                    "description": "Trail test Personal API",
                    "activityTypeDTO": {"typeKey": "trail_running"},
                    "startTimeGMT": "2026-10-20T08:00:00Z",
                    "startTimeLocal": "2026-10-20T10:00:00",
                    "distance": 14500,
                    "duration": 5400,
                    "movingDuration": 5200,
                    "elevationGain": 650,
                    "averageHR": 148,
                    "maxHR": 177,
                    "trainingEffect": 3.8,
                }
            )
        if path.startswith("/download-service/files/activity/"):
            return _FakeResponse(content=self.gpx_zip)
        if path == "/usersummary-service/v2/dailysummaries":
            return _FakeResponse(
                json_data={
                    "data": [
                        {
                            "calendarDate": "2026-10-20",
                            "totalSteps": 16200,
                            "totalDistanceMeters": 17400,
                            "activeKilocalories": 1150,
                            "bmrKilocalories": 1720,
                            "restingHeartRate": 47,
                            "minHeartRate": 44,
                            "maxHeartRate": 177,
                        }
                    ]
                }
            )
        if path.startswith("/usersummary-service/stats/steps/daily/"):
            return _FakeResponse(json_data=[{"calendarDate": "2026-10-20", "totalSteps": 16200}])
        if path.startswith("/usersummary-service/stats/stress/daily/"):
            return _FakeResponse(
                json_data=[{"calendarDate": "2026-10-20", "values": {"overallStressLevel": 26, "maxStressLevel": 74}}]
            )
        if path.startswith("/usersummary-service/stats/hydration/daily/"):
            return _FakeResponse(json_data=[{"calendarDate": "2026-10-20", "valueInML": 2400}])
        if path == "/sleep-service/sleep/dailySleepSummariesByDate":
            return _FakeResponse(
                json_data=[
                    {
                        "calendarDate": "2026-10-20",
                        "sleepTimeSeconds": 27900,
                        "deepSleepSeconds": 5400,
                        "lightSleepSeconds": 16200,
                        "remSleepSeconds": 6300,
                        "sleepScores": {"overall": {"value": 86}},
                    }
                ]
            )
        if path == "/wellness-service/wellness/bodyBattery/reports/daily":
            return _FakeResponse(
                json_data=[{"date": "2026-10-20", "lowestValue": 24, "highestValue": 95, "charged": 71, "drained": 65}]
            )
        if path.startswith("/hrv-service/hrv/daily/"):
            return _FakeResponse(
                json_data={
                    "hrvSummaries": [
                        {"calendarDate": "2026-10-20", "lastNightAvg": 78, "weeklyAvg": 75, "status": "BALANCED"}
                    ]
                }
            )
        if path.startswith("/metrics-service/metrics/maxmet/daily/"):
            return _FakeResponse(json_data=[{"generic": {"calendarDate": "2026-10-20", "vo2MaxPreciseValue": 61.4}}])
        if path.startswith("/weight-service/weight/range/"):
            return _FakeResponse(
                json_data={"dailyWeightSummaries": [{"summaryDate": "2026-10-20", "weight": 68500, "bodyFat": 11.2}]}
            )
        if path.startswith("/goal-service/goal/user/effective/weightgoal/"):
            return _FakeResponse(json_data=[{"startDate": "2026-10-01", "targetWeight": 68000}])
        if path.startswith("/wellnessactivity-service/activity/summary/range/"):
            return _FakeResponse(json_data=[{"calendarDate": "2026-10-20", "activeSeconds": 5400}])
        if path == "/sleep-service/sleep/dailySleep":
            return _FakeResponse(
                json_data={"dailySleepDTO": {"calendarDate": (params or {}).get("date"), "sleepTimeSeconds": 27900}}
            )
        if path == "/wellness-service/wellness/dailyHeartRate":
            return _FakeResponse(
                json_data={
                    "calendarDate": (params or {}).get("date"),
                    "restingHeartRate": 47,
                    "minHeartRate": 44,
                    "maxHeartRate": 177,
                }
            )
        if path.startswith("/hrv-service/hrv/"):
            d = path.rsplit("/", 1)[-1]
            return _FakeResponse(
                json_data={"hrvSummary": {"calendarDate": d, "lastNightAvg": 78, "weeklyAvg": 75, "status": "BALANCED"}}
            )
        if path.startswith("/fitnessage-service/fitnessage/v2/"):
            return _FakeResponse(json_data={"fitnessAge": 26.5})
        if path.startswith("/wellness-service/wellness/daily/spo2acclimation/"):
            return _FakeResponse(json_data={"averageSpO2": 97.2})
        if path.startswith("/nutrition-service/food/logs/"):
            return _FakeResponse(status_code=204)
        if path.startswith("/periodichealth-service/menstrualcycle/"):
            return _FakeResponse(status_code=404, text="Not enabled")
        return _FakeResponse(status_code=404, text=f"Unhandled {path}")


def _make_config(tmp_path: Path, *, encryption_key: str | None = None) -> Config:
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
        garmin_token_store=tmp_path / "garmin_tokens",
    )


def test_validation_jwt_and_date_chunks() -> None:
    assert validate_personal_api_key("  valid_api_key_12345  ") == "valid_api_key_12345"
    with pytest.raises(ValueError):
        validate_personal_api_key("   ")
    with pytest.raises(ValueError):
        validate_personal_api_key("has space inside")
    with pytest.raises(ValueError):
        validate_personal_api_key("short")

    jwt_str = _make_fake_jwt(1_800_086_400)
    assert decode_jwt_expiration(jwt_str) == 1_800_086_400.0
    with pytest.raises(GarminPersonalApiError):
        decode_jwt_expiration("not-a-jwt")

    chunks = iter_date_chunks(dt.date(2026, 1, 1), dt.date(2026, 3, 1), 28)
    assert chunks == [
        (dt.date(2026, 1, 1), dt.date(2026, 1, 28)),
        (dt.date(2026, 1, 29), dt.date(2026, 2, 25)),
        (dt.date(2026, 2, 26), dt.date(2026, 3, 1)),
    ]
    assert len(ENDPOINT_CATALOG) == 26


def test_client_token_exchange_cache_401_and_429_retry() -> None:
    router = _RoutingSession(now=1_800_000_000.0)
    sleeps: list[float] = []
    client = GarminPersonalApiClient(
        "super_secret_personal_key_12345",
        session=router,  # type: ignore[arg-type]
        clock=lambda: router.now,
        sleep_fn=sleeps.append,
    )

    # First call exchanges API key once; second call reuses cached JWT
    profile = client.get_user_profile_settings()
    assert profile["displayName"] == "Pierre Trail"
    assert len(router.post_calls) == 1
    assert router.post_calls[0][0].endswith(PERSONAL_API_TOKEN_PATH)
    assert router.post_calls[0][1]["Authorization"] == "ApiKey super_secret_personal_key_12345"

    _ = client.get_heart_rate_zones()
    assert len(router.post_calls) == 1

    # 401 triggers automatic single token refresh and retry
    router.fail_first_get_status = 401
    _ = client.get_activity_types()
    assert len(router.post_calls) == 2

    # 429 honors Retry-After (case-insensitive + 0.5s margin) and fires on_rate_limit callback
    rate_events: list[tuple[str, float, str]] = []
    client.on_rate_limit = lambda p, w, raw: rate_events.append((p, w, raw))
    router.fail_first_get_status = 429
    router.fail_first_get_headers = {"retry-after": "3"}
    _ = client.get_daily_steps("2026-10-19", "2026-10-20")
    assert sleeps == [3.5]
    assert len(rate_events) == 1
    assert rate_events[0][1] == pytest.approx(3.5)
    assert rate_events[0][2] == "3"

    # RFC 7231 HTTP-date Retry-After parsing + shared cooldown across subsequent requests
    http_date = "Wed, 21 Oct 2026 07:28:30 GMT"
    base_ts = dt.datetime(2026, 10, 21, 7, 28, 0, tzinfo=dt.timezone.utc).timestamp()
    parsed_s, raw_hdr = parse_retry_after_seconds({"Retry-After": http_date}, now=base_ts)
    assert parsed_s == pytest.approx(30.0)
    assert raw_hdr == http_date

    # Shared rate-limit window pauses next call if clock has not yet passed _rate_limit_until
    sleeps.clear()
    client._rate_limit_until = router.now + 12.0
    _ = client.get_daily_steps("2026-10-19", "2026-10-20")
    assert sleeps == [pytest.approx(12.0)]

    # Invalid activity ID rejected upfront
    with pytest.raises(GarminPersonalApiError):
        client.download_activity("not-an-int")

    # Bad key raises GarminPersonalHttpError without leaking key
    bad_client = GarminPersonalApiClient("bad-key-value-12345", session=router)  # type: ignore[arg-type]
    with pytest.raises(GarminPersonalHttpError) as exc_info:
        bad_client.ensure_token()
    assert "bad-key-value-12345" not in str(exc_info.value)


def test_extract_timeseries_from_activity_zip() -> None:
    ts_df = extract_timeseries_from_activity_zip(_make_sample_gpx_zip(), activity_id="9001001")
    assert len(ts_df) == 3
    assert {"timestamp", "hr", "elevationM", "cadence", "lat", "lon"}.issubset(ts_df.columns)
    assert float(ts_df["hr"].iloc[0]) == pytest.approx(140.0)


def test_service_encrypted_connect_full_sync_dedup_and_secret_free_export(tmp_path: Path) -> None:
    fernet_key = Fernet.generate_key().decode("ascii")
    cfg = _make_config(tmp_path, encryption_key=fernet_key)
    store = DuckDBStore(base_dir=tmp_path)
    router = _RoutingSession(now=1_800_000_000.0)

    try:
        # Seed athlete and an existing Strava activity without timeseries that should dedup + get enriched
        store.write_csv(
            "athlete.csv",
            pd.DataFrame([{"athleteId": "ath-1", "name": "Pierre", "hrRest": 47, "hrMax": 188}]),
        )
        store.write_csv(
            "activities.csv",
            pd.DataFrame(
                [
                    {
                        "activityId": "strava-777",
                        "athleteId": "ath-1",
                        "source": "strava",
                        "sportType": "RUN",
                        "name": "Footing Matinal",
                        "description": "",
                        "startTime": "2026-10-19T07:00:00Z",
                        "distanceKm": 10.0,
                        "elapsedSec": 3000,
                        "movingSec": 3000,
                        "ascentM": 120,
                        "avgHr": 142,
                        "maxHr": 165,
                        "hasTimeseries": False,
                        "polyline": None,
                        "rawJsonPath": "",
                        "raceId": "",
                    }
                ]
            ),
        )

        def _client_factory(api_key: str, **kwargs: Any) -> GarminPersonalApiClient:
            return GarminPersonalApiClient(
                api_key,
                session=router,  # type: ignore[arg-type]
                clock=lambda: router.now,
                sleep_fn=lambda _s: None,
                **kwargs,
            )

        svc = GarminPersonalImportService(storage=store, config=cfg, client_factory=_client_factory)
        raw_secret = "gp_live_secret_token_987654321"
        info = svc.connect(raw_secret, domain="garmin.com")
        assert info.connected is True
        assert info.display_name == "Pierre Trail"
        assert svc.is_connected is True

        # Ensure credential file is encrypted (no plaintext key on disk)
        cred_file = tmp_path / "garmin_tokens" / "garmin_personal_api.enc"
        assert cred_file.exists()
        assert raw_secret not in cred_file.read_text(encoding="utf-8")

        # Test connection works live
        test_res = svc.test_connection()
        assert test_res["ok"] is True
        assert test_res["display_name"] == "Pierre Trail"

        # Full sync across 35 days with all 26 endpoints enabled (forces multi-chunk requests for 28d & 31d!)
        summary = svc.sync_all(
            "ath-1",
            days=35,
            include_activities=True,
            include_health_ranges=True,
            include_daily_details=True,
            daily_detail_days=2,
            disabled_endpoints=(),
            max_workers=2,
            end_date=dt.date(2026, 10, 20),
        )

        assert summary["endpoints_total"] == 26
        assert summary["endpoints_error"] == 0
        # 23 endpoints returned data, 3 returned 204/404 cleanly marked empty (food_logs + 2 menstrual)
        assert summary["endpoints_ok"] == 23
        assert summary["endpoints_empty"] == 3
        assert summary["endpoints_skipped"] == 0
        assert summary["http_stats"]["total_requests"] > 0

        # Verify activities ingestion + deduplication + FIT ZIP timeseries enrichment
        act_stats = summary["activities"]
        assert act_stats["imported_ids"] == ["9001001"]
        assert act_stats["duplicate_ids"] == ["9001002"]
        assert act_stats["fit_files_saved"] == 2
        assert act_stats["workouts_collected"] == 1

        acts_df = store.read_csv("activities.csv")
        assert set(acts_df["activityId"].astype(str)) == {"9001001", "strava-777"}
        assert not store.read_activity_dataset("timeseries", "9001001").empty
        assert not store.read_activity_dataset("timeseries", "strava-777").empty

        # Verify normalized daily wellness table in DuckDB
        daily_df = svc.load_daily_wellness("ath-1")
        assert not daily_df.empty
        row = daily_df[daily_df["date"] == "2026-10-20"].iloc[0]
        assert float(row["steps"]) == pytest.approx(16200.0)
        assert float(row["restingHr"]) == pytest.approx(47.0)
        assert float(row["sleepSec"]) == pytest.approx(27900.0)
        assert float(row["sleepScore"]) == pytest.approx(86.0)
        assert float(row["hrvLastNightAvg"]) == pytest.approx(78.0)
        assert str(row["hrvStatus"]) == "BALANCED"
        assert float(row["vo2Max"]) == pytest.approx(61.4)
        assert float(row["weightKg"]) == pytest.approx(68.5)
        assert float(row["bodyBatteryMax"]) == pytest.approx(95.0)
        assert float(row["hydrationMl"]) == pytest.approx(2400.0)
        assert float(row["fitnessAge"]) == pytest.approx(26.5)
        assert float(row["spo2Avg"]) == pytest.approx(97.2)

        # Verify portable CSV export preserves dot decimals and excludes secrets
        export_dir = tmp_path / "portable_export"
        store.export_to_csv(export_dir)
        exported_daily = export_dir / "garmin_personal_daily.csv"
        assert exported_daily.exists()
        exported_txt = exported_daily.read_text(encoding="utf-8")
        assert "61.4" in exported_txt
        assert "68.5" in exported_txt
        assert raw_secret not in exported_txt

        # Verify JSON export bundle has no secrets and includes collected datasets
        bundle_txt = svc.build_export_bundle_json("ath-1")
        assert raw_secret not in bundle_txt
        bundle = json.loads(bundle_txt)
        assert "profile_settings" in bundle["datasets"]
        assert "heart_rate_zones" in bundle["datasets"]
        assert "hrv_summaries" in bundle["datasets"]

        # Disconnect removes encrypted file cleanly
        assert svc.disconnect() is True
        assert svc.is_connected is False
    finally:
        store.close()


def test_per_endpoint_opt_out_defaults_persistence_and_v2_nested_parsing(tmp_path: Path) -> None:
    fernet_key = Fernet.generate_key().decode("ascii")
    cfg = _make_config(tmp_path, encryption_key=fernet_key)
    store = DuckDBStore(base_dir=tmp_path)
    router = _RoutingSession(now=1_800_000_000.0)

    try:

        def _client_factory(api_key: str, **kwargs: Any) -> GarminPersonalApiClient:
            return GarminPersonalApiClient(
                api_key,
                session=router,  # type: ignore[arg-type]
                clock=lambda: router.now,
                sleep_fn=lambda _s: None,
                **kwargs,
            )

        svc = GarminPersonalImportService(storage=store, config=cfg, client_factory=_client_factory)
        # Default opt-outs exclude nutrition, menstrual, weight_goals
        defaults = svc.load_disabled_endpoints()
        assert {"food_logs", "menstrual_cycle_summary", "menstrual_cycle_day_view", "weight_goals"}.issubset(defaults)
        assert defaults == set(DEFAULT_DISABLED_ENDPOINTS)

        # Save custom opt-outs including an activity sub-endpoint
        custom = svc.save_disabled_endpoints([*defaults, "activity_workouts", "hydration"])
        assert "activity_workouts" in custom and "hydration" in custom
        assert svc.load_disabled_endpoints() == custom

        svc.connect("gp_opt_out_secret_99999", domain="garmin.com")
        router.get_calls.clear()
        summary = svc.sync_all(
            "ath-opt",
            days=2,
            daily_detail_days=2,
            max_workers=1,
            end_date=dt.date(2026, 10, 20),
        )
        by_id = {ep["endpoint_id"]: ep for ep in summary["endpoints"]}
        for skipped_id in (
            "food_logs",
            "menstrual_cycle_summary",
            "menstrual_cycle_day_view",
            "weight_goals",
            "activity_workouts",
            "hydration",
        ):
            assert by_id[skipped_id]["status"] == "skipped"
            assert by_id[skipped_id]["requests_made"] == 0
        called_urls = [u for u, _, _ in router.get_calls]
        assert not any(
            "food/logs" in u or "menstrualcycle" in u or "weightgoal" in u or "/workouts" in u for u in called_urls
        )

        # Real Garmin Personal API v2 nested daily_summaries + bodyBatteryValuesArray extraction
        rows = _build_daily_wellness_rows(
            "ath-opt",
            {
                "daily_summaries": [
                    {
                        "calendarDate": "2027-01-01",
                        "movement": {"steps": {"value": 2791, "distanceInMeters": 2324.0}},
                        "calories": {"burnedResting": 1430, "burnedActive": 72},
                        "heartRate": {"minValue": 58, "maxValue": 102, "restingValue": 61},
                        "stress": {"avgLevel": 32, "maxLevel": 84},
                        "bodyBattery": {"minValue": 65, "maxValue": 86, "chargedValue": 13, "drainedValue": 34},
                        "respiration": {"avgValue": 15},
                        "pulseOx": {"avgValue": 98},
                    },
                    {
                        "calendarDate": "2026-12-30",
                        "stress": {"avgLevel": -1, "maxLevel": -1},
                    },
                ],
                "body_battery": [
                    {
                        "date": "2026-12-31",
                        "charged": 50,
                        "drained": 45,
                        "bodyBatteryValuesArray": [[1798700000000, 41], [1798710000000, 91]],
                    }
                ],
                "fitness_age": {"2027-01-01": {"fitnessAge": 19.4434}},
            },
        )
        assert rows["2027-01-01"]["steps"] == pytest.approx(2791.0)
        assert rows["2027-01-01"]["activeKcal"] == pytest.approx(72.0)
        assert rows["2027-01-01"]["bmrKcal"] == pytest.approx(1430.0)
        assert rows["2027-01-01"]["restingHr"] == pytest.approx(61.0)
        assert rows["2027-01-01"]["maxStress"] == pytest.approx(84.0)
        assert rows["2027-01-01"]["bodyBatteryMin"] == pytest.approx(65.0)
        assert rows["2027-01-01"]["bodyBatteryMax"] == pytest.approx(86.0)
        assert rows["2027-01-01"]["respirationAvg"] == pytest.approx(15.0)
        assert rows["2027-01-01"]["spo2Avg"] == pytest.approx(98.0)
        assert rows["2027-01-01"]["fitnessAge"] == pytest.approx(19.4)
        assert rows["2026-12-31"]["bodyBatteryMin"] == pytest.approx(41.0)
        assert rows["2026-12-31"]["bodyBatteryMax"] == pytest.approx(91.0)
        assert "avgStress" not in rows["2026-12-30"]
        assert "maxStress" not in rows["2026-12-30"]
    finally:
        store.close()
