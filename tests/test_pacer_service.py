"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Tests for pacer service.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from persistence.csv_storage import CsvStorage
from services.pacer_service import PacerService


@pytest.fixture
def storage(tmp_path: Path) -> CsvStorage:
    """Create a temporary CSV storage."""
    return CsvStorage(base_dir=tmp_path)


@pytest.fixture
def pacer_service(storage: CsvStorage) -> PacerService:
    """Create a pacer service instance."""
    return PacerService(storage)


def test_segment_activity_with_actual_pace_seeds_speed_and_time(pacer_service: PacerService, monkeypatch):
    metrics_df = pd.DataFrame(
        {
            "cumulated_distance": [0.0, 0.5, 1.0, 1.5],
            "paceKmh": [10.0, 10.0, 12.0, 12.0],
        }
    )
    segments_df = pd.DataFrame(
        [
            {
                "segmentId": 0,
                "startKm": 0.0,
                "endKm": 1.0,
                "distanceKm": 1.0,
                "distanceEqKm": 1.2,
                "type": "flat",
                "speedKmh": 0.0,
                "speedEqKmh": 0.0,
                "timeSec": 0,
            },
            {
                "segmentId": 1,
                "startKm": 1.0,
                "endKm": 2.0,
                "distanceKm": 1.0,
                "distanceEqKm": 1.0,
                "type": "flat",
                "speedKmh": 0.0,
                "speedEqKmh": 0.0,
                "timeSec": 0,
            },
        ]
    )
    monkeypatch.setattr(pacer_service, "segment_course", lambda *_args, **_kwargs: segments_df)

    result = pacer_service.segment_activity_with_actual_pace(metrics_df)

    assert result["speedKmh"].tolist() == [10.0, 12.0]
    assert result["timeSec"].tolist() == [360, 300]
    assert result["speedEqKmh"].tolist() == [12.0, 12.0]
