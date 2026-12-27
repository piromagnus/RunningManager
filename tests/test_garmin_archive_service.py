"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Tests for Garmin GDPR / track ZIP archive import.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from persistence.csv_storage import CsvStorage
from persistence.repositories import ActivitiesRepo
from services import garmin_archive_service
from services.garmin_archive_service import GarminArchiveService
from utils.config import Config

SAMPLE_GPX = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="Garmin Connect"
     xmlns="http://www.topografix.com/GPX/1/1"
     xmlns:gpxtpx="http://www.garmin.com/xmlschemas/TrackPointExtension/v1">
  <trk>
    <name>Trail Belledonne</name>
    <trkseg>
      <trkpt lat="45.1000" lon="5.9000">
        <ele>1000</ele>
        <time>2025-07-10T07:00:00Z</time>
        <extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>138</gpxtpx:hr></gpxtpx:TrackPointExtension></extensions>
      </trkpt>
      <trkpt lat="45.1010" lon="5.9000">
        <ele>1020</ele>
        <time>2025-07-10T07:01:00Z</time>
        <extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>148</gpxtpx:hr></gpxtpx:TrackPointExtension></extensions>
      </trkpt>
      <trkpt lat="45.1020" lon="5.9000">
        <ele>1050</ele>
        <time>2025-07-10T07:02:00Z</time>
        <extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>158</gpxtpx:hr></gpxtpx:TrackPointExtension></extensions>
      </trkpt>
    </trkseg>
  </trk>
</gpx>
"""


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
        encryption_key=None,
        timeseries_dir=timeseries_dir,
        raw_strava_dir=tmp_path / "raw" / "strava",
        laps_dir=tmp_path / "laps",
        mapbox_token=None,
        metrics_ts_dir=metrics_ts_dir,
        speed_profile_dir=speed_profile_dir,
        n_cluster=5,
    )


def _make_zip(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            zf.writestr(name, data)
    return buf.getvalue()


def test_import_gdpr_archive_with_nested_zip_and_cm_ms_units(
    tmp_path: Path, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    recomputed: list[list[str]] = []

    class FakeMetricsService:
        def __init__(self, storage: CsvStorage, config: Config) -> None:
            pass

        def recompute_for_activities(self, activity_ids: list[str]) -> None:
            recomputed.append(activity_ids)

    monkeypatch.setattr(garmin_archive_service, "MetricsComputationService", FakeMetricsService)

    nested_tracks = _make_zip(
        {
            "runner@example.com_189990001.gpx": SAMPLE_GPX,
            "runner@example.com_189990001_WELLNESS.fit": b"not-an-activity",
        }
    )
    summarized = [
        {
            "summarizedActivitiesExport": [
                {
                    "activityId": 189990001,
                    "name": "Trail Belledonne",
                    "activityType": "trail_running",
                    "beginTimestamp": 1752130800000,
                    "startTimeGmt": 1752130800000,
                    "startTimeLocal": 1752138000000,
                    "distance": 1450000.0,  # 14.5 km in cm
                    "duration": 5400000.0,  # 5400 s in ms
                    "elapsedDuration": 5600000.0,
                    "movingDuration": 5200000.0,
                    "elevationGain": 82000.0,  # 820 m in cm
                    "avgHr": 149.0,
                    "maxHr": 176.0,
                },
                {
                    "activityId": 189990002,
                    "name": "Footing sans trace",
                    "activityType": "running",
                    "beginTimestamp": 1752217200000,
                    "distance": 800000.0,
                    "duration": 2400000.0,
                },
            ]
        }
    ]
    archive_bytes = _make_zip(
        {
            "DI_CONNECT/DI-Connect-Fitness/runner@example.com_0_summarizedActivities.json": json.dumps(
                summarized
            ),
            "DI_CONNECT/DI-Connect-Uploaded-Files/UploadedFiles_0-_Part1.zip": nested_tracks,
        }
    )

    storage = CsvStorage(base_dir=tmp_path)
    service = GarminArchiveService(storage=storage, config=config)
    progress_calls: list[tuple[int, int, str]] = []

    stats = service.import_garmin_archive(
        archive_bytes,
        "ath-1",
        progress_callback=lambda cur, tot, label: progress_calls.append((cur, tot, label)),
    )

    assert stats["imported"] == 2
    assert stats["merged"] == 0
    assert stats["already_complete"] == 0
    assert stats["missing_file"] == 1
    assert stats["parse_failed"] == 0
    assert stats["touched_ids"] == ["189990001", "189990002"]
    assert recomputed == [["189990001", "189990002"]]
    assert len(progress_calls) == 2

    repo = ActivitiesRepo(storage)
    trail = repo.get("189990001")
    assert trail is not None
    assert trail["source"] == "garmin"
    assert trail["sportType"] == "TRAIL_RUN"
    assert float(trail["distanceKm"]) == pytest.approx(14.5)
    assert float(trail["elapsedSec"]) == pytest.approx(5600.0)
    assert float(trail["movingSec"]) == pytest.approx(5200.0)
    assert float(trail["ascentM"]) == pytest.approx(820.0)
    assert float(trail["avgHr"]) == pytest.approx(149.0)
    assert bool(trail["hasTimeseries"]) is True

    ts = pd.read_csv(config.timeseries_dir / "189990001.csv")
    assert len(ts) == 3
    assert ts["hr"].tolist() == [138.0, 148.0, 158.0]

    # Idempotent re-import produces no duplicates and marks already_complete
    recomputed.clear()
    second = service.import_garmin_archive(archive_bytes, "ath-1")
    assert second["imported"] == 0
    assert second["merged"] == 0
    assert second["already_complete"] == 2
    assert second["touched_ids"] == []
    assert recomputed == []


def test_import_merges_into_existing_activity_without_overwriting_rich_fields(
    tmp_path: Path, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        garmin_archive_service,
        "MetricsComputationService",
        type(
            "FakeMetrics",
            (),
            {"__init__": lambda self, *a, **kw: None, "recompute_for_activities": lambda self, ids: None},
        ),
    )

    storage = CsvStorage(base_dir=tmp_path)
    raw_dir = config.data_dir / "raw" / "garmin"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / "200001234.json"
    raw_file.write_text(
        json.dumps(
            {
                "id": "200001234",
                "name": "Nom API existant",
                "garminActivityDetails": {"kept": True},
            }
        ),
        encoding="utf-8",
    )
    ActivitiesRepo(storage).create(
        {
            "activityId": "200001234",
            "athleteId": "ath-1",
            "source": "garmin",
            "sportType": "RUN",
            "name": "Nom API existant",
            "startTime": "2025-07-10T07:00:00+00:00",
            "distanceKm": 10.0,
            "elapsedSec": 3000,
            "movingSec": 2950,
            "ascentM": None,
            "avgHr": None,
            "maxHr": None,
            "hasTimeseries": False,
            "polyline": None,
            "rawJsonPath": "raw/garmin/200001234.json",
        }
    )

    archive_bytes = _make_zip(
        {
            "DI_CONNECT/DI-Connect-Fitness/u_0_summarizedActivities.json": json.dumps(
                [
                    {
                        "summarizedActivitiesExport": [
                            {
                                "activityId": 200001234,
                                "name": "Nom Archive",
                                "activityType": "running",
                                "beginTimestamp": 1752130800000,
                                "distance": 1000000.0,
                                "duration": 3000000.0,
                                "elevationGain": 25000.0,
                                "avgHr": 152.0,
                                "maxHr": 179.0,
                            }
                        ]
                    }
                ]
            ),
            "200001234_ACTIVITY.gpx": SAMPLE_GPX,
        }
    )

    service = GarminArchiveService(storage=storage, config=config)
    stats = service.import_garmin_archive(archive_bytes, "ath-1")

    assert stats["imported"] == 0
    assert stats["merged"] == 1
    assert stats["touched_ids"] == ["200001234"]

    updated = ActivitiesRepo(storage).get("200001234")
    assert updated is not None
    assert updated["name"] == "Nom API existant"
    assert float(updated["ascentM"]) == pytest.approx(250.0)
    assert float(updated["avgHr"]) == pytest.approx(152.0)
    assert bool(updated["hasTimeseries"]) is True

    merged_raw = json.loads(raw_file.read_text(encoding="utf-8"))
    assert merged_raw["name"] == "Nom API existant"
    assert merged_raw["garminActivityDetails"] == {"kept": True}
    assert merged_raw["total_elevation_gain"] == pytest.approx(250.0)


def test_import_track_only_zip_without_summary_json(
    tmp_path: Path, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        garmin_archive_service,
        "MetricsComputationService",
        type(
            "FakeMetrics",
            (),
            {"__init__": lambda self, *a, **kw: None, "recompute_for_activities": lambda self, ids: None},
        ),
    )

    archive_bytes = _make_zip(
        {
            "300009999_ACTIVITY.gpx": SAMPLE_GPX,
            "300009998_corrupt.gpx": "<gpx><broken",
        }
    )
    storage = CsvStorage(base_dir=tmp_path)
    service = GarminArchiveService(storage=storage, config=config)

    stats = service.import_garmin_archive(archive_bytes, "ath-1")

    assert stats["imported"] == 2
    assert stats["parse_failed"] == 1
    row = ActivitiesRepo(storage).get("300009999")
    assert row is not None
    assert row["source"] == "garmin"
    assert bool(row["hasTimeseries"]) is True
    assert float(row["ascentM"]) == pytest.approx(50.0)
    assert float(row["avgHr"]) == pytest.approx(148.0)
    assert float(row["distanceKm"]) > 0.2


def test_import_rejects_empty_archive_or_athlete(tmp_path: Path, config: Config) -> None:
    service = GarminArchiveService(storage=CsvStorage(base_dir=tmp_path), config=config)
    empty_zip = _make_zip({"readme.txt": "nothing here"})

    with pytest.raises(ValueError, match="athlete_id"):
        service.import_garmin_archive(empty_zip, "")

    with pytest.raises(RuntimeError, match="Archive Garmin invalide"):
        service.import_garmin_archive(empty_zip, "ath-1")
