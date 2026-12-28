"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

import datetime as dt

import pandas as pd

from persistence.csv_storage import CsvStorage
from services.analytics_service import AnalyticsService


def test_activity_category_weekly_breakdown_groups_by_week(tmp_path):
    storage = CsvStorage(tmp_path)
    metrics_path = storage.base_dir / "activities_metrics.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "activityId": "run-1",
                "athleteId": "ath1",
                "startDate": "2025-05-05",
                "category": "RUN",
                "distanceKm": 10.0,
                "distanceEqKm": 10.0,
                "timeSec": 3600.0,
                "trimp": 50.0,
            },
            {
                "activityId": "trail-1",
                "athleteId": "ath1",
                "startDate": "2025-05-12",
                "category": "TRAIL_RUN",
                "distanceKm": 5.0,
                "distanceEqKm": 6.0,
                "timeSec": 1800.0,
                "trimp": 30.0,
            },
        ]
    ).to_csv(metrics_path, index=False)

    service = AnalyticsService(storage)
    weekly = service.activity_category_weekly_breakdown(
        athlete_id="ath1",
        metric_label="Distance",
        selected_types=["RUN", "TRAIL_RUN"],
        start_date=dt.date(2025, 5, 1),
        end_date=dt.date(2025, 5, 31),
    )
    assert len(weekly) == 2
    assert set(weekly["category"]) == {"RUN", "TRAIL_RUN"}
    assert weekly["value"].sum() == 15.0
