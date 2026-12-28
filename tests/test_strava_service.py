"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from cryptography.fernet import Fernet

from persistence.csv_storage import CsvStorage
from persistence.repositories import ActivitiesMetricsRepo, AthletesRepo
from services.strava_service import API_BASE, TOKEN_URL, StravaService
from utils.config import Config
from utils.crypto import decrypt_text, get_fernet


class FakeResponse:
    def __init__(self, status_code: int, payload: Any = None, headers: Optional[Dict[str, str]] = None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        text = json.dumps(self._payload)
        self._text = text
        self.content = text.encode()

    def json(self) -> Any:
        return self._payload

    @property
    def text(self) -> str:
        return self._text


class FakeSession:
    def __init__(self, responses: List[Tuple[str, str, FakeResponse]]):
        self._queue = responses
        self.calls: List[Tuple[str, str, Dict[str, Any]]] = []

    def request(self, method: str, url: str, **kwargs) -> FakeResponse:
        self.calls.append((method, url, kwargs))
        if not self._queue:
            raise AssertionError(f"Unexpected request {method} {url}")
        expected_method, expected_url, response = self._queue.pop(0)
        assert expected_method == method
        assert expected_url == url
        return response

    @property
    def empty(self) -> bool:
        return not self._queue


@pytest.fixture
def config(tmp_path: Path) -> Config:
    key = Fernet.generate_key().decode()
    timeseries_dir = tmp_path / "timeseries"
    raw_dir = tmp_path / "raw" / "strava"
    laps_dir = tmp_path / "laps"
    metrics_ts_dir = tmp_path / "metrics_ts"
    speed_profile_dir = tmp_path / "speed_profil"
    timeseries_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    laps_dir.mkdir(parents=True, exist_ok=True)
    metrics_ts_dir.mkdir(parents=True, exist_ok=True)
    speed_profile_dir.mkdir(parents=True, exist_ok=True)
    return Config(
        strava_client_id="1234",
        strava_client_secret="top-secret",
        strava_redirect_uri="http://localhost/callback",
        data_dir=tmp_path,
        encryption_key=key,
        timeseries_dir=timeseries_dir,
        raw_strava_dir=raw_dir,
        laps_dir=laps_dir,
        mapbox_token=None,
        metrics_ts_dir=metrics_ts_dir,
        speed_profile_dir=speed_profile_dir,
        n_cluster=5,
    )


@pytest.fixture
def storage(config: Config) -> CsvStorage:
    return CsvStorage(base_dir=config.data_dir)


def test_exchange_code_encrypts_tokens(storage: CsvStorage, config: Config) -> None:
    responses = [
        (
            "POST",
            TOKEN_URL,
            FakeResponse(
                200,
                {
                    "access_token": "access-1",
                    "refresh_token": "refresh-1",
                    "expires_at": int(dt.datetime.now(dt.timezone.utc).timestamp()) + 3600,
                },
            ),
        )
    ]
    session = FakeSession(responses)
    service = StravaService(storage=storage, config=config, session=session)

    service.exchange_code("athlete-1", "code-xyz")
    method, url, kwargs = session.calls[0]
    assert method == "POST"
    assert url == TOKEN_URL
    assert kwargs["data"]["redirect_uri"] == config.strava_redirect_uri

    df = service.tokens.list(athleteId="athlete-1")
    assert len(df) == 1
    row = df.iloc[0]
    assert row["provider"] == "strava"
    assert row["accessTokenEnc"] != "access-1"
    fernet = get_fernet(config.encryption_key)
    assert decrypt_text(fernet, row["accessTokenEnc"]) == "access-1"
    assert decrypt_text(fernet, row["refreshTokenEnc"]) == "refresh-1"
    assert session.empty


def test_sync_applies_metrics_after_api_error(storage: CsvStorage, config: Config) -> None:
    now = dt.datetime(2024, 1, 20, tzinfo=dt.timezone.utc)
    expires_at = int((now + dt.timedelta(hours=1)).timestamp())
    first_id = "111"
    second_id = "222"
    AthletesRepo(storage).create(
        {
            "athleteId": "athlete-1",
            "coachId": "coach-1",
            "name": "Test",
            "hrRest": 50,
            "hrMax": 190,
        }
    )
    detail_payload = {
        "distance": 10000.0,
        "elapsed_time": 4000,
        "moving_time": 3900,
        "total_elevation_gain": 250.5,
        "average_heartrate": 142.2,
        "max_heartrate": 165.0,
        "start_date": "2024-01-19T07:00:00Z",
        "start_date_local": "2024-01-19T08:00:00+01:00",
        "map": {"summary_polyline": "abcd"},
    }
    responses = [
        (
            "POST",
            TOKEN_URL,
            FakeResponse(
                200,
                {
                    "access_token": "token-abc",
                    "refresh_token": "refresh-abc",
                    "expires_at": expires_at,
                },
            ),
        ),
        (
            "GET",
            f"{API_BASE}/athlete/activities",
            FakeResponse(
                200,
                [
                    {"id": int(first_id), "start_date": "2024-01-19T07:00:00Z"},
                    {"id": int(second_id), "start_date": "2024-01-18T07:00:00Z"},
                ],
            ),
        ),
        (
            "GET",
            f"{API_BASE}/activities/{first_id}",
            FakeResponse(200, {"id": int(first_id), **detail_payload}),
        ),
        (
            "GET",
            f"{API_BASE}/activities/{first_id}/streams",
            FakeResponse(
                200,
                {
                    "time": {"data": [0, 10]},
                    "heartrate": {"data": [120, 130]},
                    "velocity_smooth": {"data": [3.0, 3.5]},
                    "altitude": {"data": [200.0, 201.5]},
                    "cadence": {"data": [80, 82]},
                    "latlng": {"data": [[48.1, 2.3], [48.1001, 2.3001]]},
                },
            ),
        ),
        (
            "GET",
            f"{API_BASE}/activities/{second_id}",
            FakeResponse(429, {"message": "rate limit"}),
        ),
    ]
    session = FakeSession(responses)
    service = StravaService(
        storage=storage,
        config=config,
        session=session,
        now_fn=lambda: now,
        max_retries=1,
    )
    service.exchange_code("athlete-1", "auth-code")

    with pytest.raises(RuntimeError, match="rate limit exceeded"):
        service.sync_last_n_days("athlete-1", 7)

    metrics_df = ActivitiesMetricsRepo(storage).list()
    assert str(first_id) in set(metrics_df["activityId"].astype(str))
    assert str(second_id) not in set(metrics_df["activityId"].astype(str))
