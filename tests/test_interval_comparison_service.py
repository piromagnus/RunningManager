"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from pathlib import Path

import pandas as pd
import pytest

from persistence.csv_storage import CsvStorage
from services.interval_comparison_service import IntervalComparisonService
from utils.config import Config


@pytest.fixture
def config(tmp_path: Path) -> Config:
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
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=tmp_path,
        encryption_key=None,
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


@pytest.fixture
def service(storage: CsvStorage, config: Config) -> IntervalComparisonService:
    return IntervalComparisonService(storage=storage, config=config)


def test_compare_moves_unmatched_laps_to_end_and_fuses(service: IntervalComparisonService, config: Config) -> None:
    activity_id = "act-interval"
    pd.DataFrame(
        {
            "lapIndex": [1, 2, 3, 4, 5, 6, 7],
            "label": ["Run", "Run", "Recovery", "Run", "Recovery", "Recovery", "Recovery"],
            "startTime": [
                "2026-01-01T10:00:00Z",
                "2026-01-01T10:03:20Z",
                "2026-01-01T10:03:52Z",
                "2026-01-01T10:04:20Z",
                "2026-01-01T10:04:51Z",
                "2026-01-01T10:05:20Z",
                "2026-01-01T10:07:00Z",
            ],
            "timeSec": [200, 32, 28, 31, 29, 100, 80],
            "distanceKm": [0.45, 0.16, 0.07, 0.15, 0.07, 0.20, 0.14],
            "avgSpeedKmh": [8.1, 18.0, 9.0, 17.4, 8.7, 7.2, 6.6],
            "distanceEqKm": [0.45, 0.16, 0.07, 0.15, 0.07, 0.20, 0.14],
            "avgHr": [132, 172, 142, 170, 140, 128, 124],
            "ascentM": [2, 0, 0, 0, 0, 0, 0],
        }
    ).to_csv(config.laps_dir / f"{activity_id}.csv", index=False)

    planned_session = {
        "stepsJson": {
            "preBlocks": [],
            "loops": [
                {
                    "repeats": 2,
                    "actions": [
                        {"kind": "run", "sec": 30},
                        {"kind": "recovery", "sec": 30},
                    ],
                }
            ],
            "postBlocks": [],
        }
    }

    matches = service.compare(activity_id, planned_session)
    assert len(matches) == 5

    assert [entry.match_status for entry in matches[:4]] == ["matched", "matched", "matched", "matched"]
    assert [entry.planned.index for entry in matches[:4] if entry.planned is not None] == [1, 2, 3, 4]

    assert matches[4].match_status == "actual_only"
    assert [lap.lap_index for lap in matches[4].laps] == [1, 6, 7]
