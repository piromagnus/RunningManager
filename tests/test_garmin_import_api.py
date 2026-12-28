"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet

from persistence.csv_storage import CsvStorage
from services.garmin_import_api import GarminImportService
from utils.config import Config


class _FakeGarth:
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def dumps(self) -> str:
        return self.payload


class FakeGarmin:
    def __init__(self, activities: list[dict[str, Any]], token_payload: str = "secret-garth-token") -> None:
        self.activities = activities
        self.login_args: list[str | None] = []
        self.activity_requests: list[str] = []
        self.started_at = dt.datetime.now(dt.timezone.utc)
        self.garth = _FakeGarth(token_payload)

    def login(self, tokenstore: str | None = None) -> None:
        self.login_args.append(tokenstore)

    def get_activities(self, start: int = 0, limit: int = 20, activitytype: str | None = None):
        return self.activities[start : start + limit]

    def get_activity(self, activity_id: str) -> dict[str, Any]:
        self.activity_requests.append(activity_id)
        return {
            "activityId": int(activity_id),
            "activityName": "Trail test",
            "activityTypeDTO": {"typeKey": "trail_running"},
            "startTimeLocal": self.started_at.isoformat(),
            "startTimeGMT": self.started_at.isoformat(),
            "distance": 12000,
            "duration": 5400,
            "movingDuration": 5100,
            "elevationGain": 450,
            "averageHR": 145,
            "maxHR": 178,
        }

    def get_activity_details(self, activity_id: str) -> dict[str, Any]:
        start_timestamp = int(self.started_at.timestamp() * 1000)
        return {
            "metricDescriptors": [
                {"key": "directTimestamp"},
                {"key": "directDistance"},
                {"key": "directSpeed"},
                {"key": "directHeartRate"},
                {"key": "directLatitude"},
                {"key": "directLongitude"},
                {"key": "directElevation"},
                {"key": "directRunCadence"},
            ],
            "activityDetailMetrics": [
                {
                    "metrics": [
                        start_timestamp,
                        0,
                        2.5,
                        120,
                        45.1,
                        6.1,
                        250,
                        80,
                    ]
                },
                {
                    "metrics": [
                        start_timestamp + 1000,
                        2.5,
                        3.0,
                        130,
                        -45.2,
                        -6.2,
                        251,
                        82,
                    ]
                },
            ],
        }


@pytest.fixture
def config(tmp_path: Path) -> Config:
    timeseries_dir = tmp_path / "timeseries"
    metrics_ts_dir = tmp_path / "metrics_ts"
    speed_profile_dir = tmp_path / "speed_profil"
    for path in (timeseries_dir, metrics_ts_dir, speed_profile_dir):
        path.mkdir(parents=True)
    return Config(
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=tmp_path,
        encryption_key=Fernet.generate_key().decode("ascii"),
        timeseries_dir=timeseries_dir,
        raw_strava_dir=tmp_path / "raw" / "strava",
        laps_dir=tmp_path / "laps",
        mapbox_token=None,
        metrics_ts_dir=metrics_ts_dir,
        speed_profile_dir=speed_profile_dir,
        n_cluster=5,
        garmin_email="garmin@example.com",
        garmin_password="test-password",
        garmin_token_store=tmp_path / "garmin_tokens",
    )


def test_sync_requires_encryption_key_and_reuses_encrypted_token(
    tmp_path: Path, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_key_service = GarminImportService(
        storage=CsvStorage(base_dir=tmp_path),
        config=replace(config, encryption_key=None),
        client_factory=lambda **kwargs: FakeGarmin([]),
    )
    with pytest.raises(RuntimeError, match="ENCRYPTION_KEY"):
        no_key_service.sync_last_n_days("athlete-1", 14)

    first_client = FakeGarmin([], token_payload="garmin-oauth-secret-payload")
    second_client = FakeGarmin([], token_payload="garmin-oauth-secret-payload")
    clients = iter([first_client, second_client])
    service = GarminImportService(
        storage=CsvStorage(base_dir=tmp_path),
        config=config,
        client_factory=lambda **kwargs: next(clients),
    )

    assert service.sync_last_n_days("athlete-1", 14) == []
    assert first_client.login_args == [None]

    assert service.sync_last_n_days("athlete-1", 14) == []
    assert second_client.login_args == ["garmin-oauth-secret-payload"]
