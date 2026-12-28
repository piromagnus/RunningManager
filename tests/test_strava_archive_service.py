"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Tests for Strava GDPR archive import and sync merge enrichment.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pytest
from cryptography.fernet import Fernet

from persistence.csv_storage import CsvStorage
from persistence.repositories import AthletesRepo
from services.strava_archive_service import StravaArchiveService
from utils.config import Config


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
    for path in (timeseries_dir, raw_dir, laps_dir, metrics_ts_dir, speed_profile_dir):
        path.mkdir(parents=True, exist_ok=True)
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


def _sample_gpx(*, points: int = 5, with_hr: bool = True) -> bytes:
    trkpts = []
    for i in range(points):
        lat = 45.0 + i * 0.001
        lon = 5.0 + i * 0.001
        ele = 100 + i
        hr = 140 + i
        ts = f"2024-01-19T08:00:{i:02d}Z"
        hr_xml = (
            f"<extensions><gpxtpx:TrackPointExtension xmlns:gpxtpx="
            f'"http://www.garmin.com/xmlschemas/TrackPointExtension/v1">'
            f"<gpxtpx:hr>{hr}</gpxtpx:hr></gpxtpx:TrackPointExtension></extensions>"
            if with_hr
            else ""
        )
        trkpts.append(f'<trkpt lat="{lat}" lon="{lon}"><ele>{ele}</ele><time>{ts}</time>{hr_xml}</trkpt>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">'
        f"<trk><trkseg>{''.join(trkpts)}</trkseg></trk></gpx>"
    ).encode()


def _build_archive_zip(
    *,
    activity_id: str = "11277623453",
    filename: str = "activities/11277623453.gpx",
    include_track: bool = True,
) -> bytes:
    # Quote date fields that contain commas (official Strava export quotes them)
    csv_content = (
        "Activity ID,Activity Date,Activity Name,Activity Type,"
        "Elapsed Time,Moving Time,Distance,Elevation Gain,"
        "Average Heart Rate,Max Heart Rate,Filename\n"
        f'{activity_id},"Jan 19, 2024, 8:00:00 AM",Morning Run,Run,'
        f"3600,3500,10000,120,142,165,{filename}\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("activities.csv", csv_content)
        if include_track:
            zf.writestr(filename, _sample_gpx(points=8))
    return buffer.getvalue()


def test_archive_import_creates_artifacts(storage: CsvStorage, config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    AthletesRepo(storage).create(
        {
            "athleteId": "athlete-1",
            "coachId": "coach-1",
            "name": "Test",
            "hrRest": 50,
            "hrMax": 190,
        }
    )
    service = StravaArchiveService(storage=storage, config=config)
    monkeypatch.setattr(
        service.strava,
        "_apply_sync_metrics",
        lambda **kwargs: None,
    )

    activity_id = "11277623453"
    result = service.import_strava_archive(
        _build_archive_zip(activity_id=activity_id),
        "athlete-1",
    )
    assert result["imported"] == 1
    assert result["merged"] == 0
    assert activity_id in result["touched_ids"]

    row = service.strava.activities.get(activity_id)
    assert row is not None
    assert str(row["activityId"]) == activity_id
    assert row["source"] == "strava"
    assert row["sportType"] == "Run"

    raw_path = config.raw_strava_dir / f"{activity_id}.json"
    assert raw_path.exists()
    detail = json.loads(raw_path.read_text(encoding="utf-8"))
    assert str(detail["id"]) == activity_id

    ts_path = config.timeseries_dir / f"{activity_id}.csv"
    assert ts_path.exists()
    ts_df = pd.read_csv(ts_path)
    assert not ts_df.empty
    assert list(ts_df.columns) == [
        "timestamp",
        "hr",
        "paceKmh",
        "elevationM",
        "cadence",
        "lat",
        "lon",
    ]
