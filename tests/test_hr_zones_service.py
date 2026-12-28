"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from persistence.csv_storage import CsvStorage
from services.hr_zones_service import HrZonesService
from services.timeseries_service import TimeseriesService
from utils.config import Config

DEFAULT_HR_ZONE_COUNT = 5
DEFAULT_HR_ZONE_WINDOW_DAYS = 90


def _build_cfg(tmp_path: Path) -> Config:
    data_dir = tmp_path
    timeseries_dir = data_dir / "timeseries"
    raw_dir = data_dir / "raw" / "strava"
    laps_dir = data_dir / "laps"
    metrics_ts_dir = data_dir / "metrics_ts"
    speed_profile_dir = data_dir / "speed_profil"
    timeseries_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    laps_dir.mkdir(parents=True, exist_ok=True)
    metrics_ts_dir.mkdir(parents=True, exist_ok=True)
    speed_profile_dir.mkdir(parents=True, exist_ok=True)
    return Config(
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=data_dir,
        encryption_key=None,
        timeseries_dir=timeseries_dir,
        raw_strava_dir=raw_dir,
        laps_dir=laps_dir,
        mapbox_token=None,
        metrics_ts_dir=metrics_ts_dir,
        speed_profile_dir=speed_profile_dir,
        n_cluster=5,
    )


def _write_activity_timeseries(cfg: Config, activity_id: str, *, include_metrics_ts: bool = True) -> None:
    timestamps = pd.date_range("2025-01-01T08:00:00Z", periods=300, freq="s")
    hr = np.concatenate(
        [
            np.full(60, 120.0),
            np.full(60, 135.0),
            np.full(60, 150.0),
            np.full(60, 165.0),
            np.full(60, 180.0),
        ]
    )
    pace = np.concatenate(
        [
            np.full(60, 8.0),
            np.full(60, 9.0),
            np.full(60, 10.0),
            np.full(60, 11.0),
            np.full(60, 12.0),
        ]
    )
    pd.DataFrame(
        {
            "timestamp": timestamps.astype(str),
            "hr": hr,
            "paceKmh": pace,
        }
    ).to_csv(cfg.timeseries_dir / f"{activity_id}.csv", index=False)

    if include_metrics_ts:
        speedeq = np.linspace(8.5, 12.5, 300)
        pd.DataFrame({"speedeq_smooth": speedeq}).to_csv(
            cfg.metrics_ts_dir / f"{activity_id}.csv",
            index=False,
        )


def _write_constant_hr_timeseries(
    cfg: Config,
    activity_id: str,
    *,
    hr: float,
    pace_kmh: float,
    points: int = 180,
) -> None:
    timestamps = pd.date_range("2025-02-01T08:00:00Z", periods=points, freq="s")
    pd.DataFrame(
        {
            "timestamp": timestamps.astype(str),
            "hr": [hr] * points,
            "paceKmh": [pace_kmh] * points,
        }
    ).to_csv(cfg.timeseries_dir / f"{activity_id}.csv", index=False)


def _write_activities_metrics(storage: CsvStorage) -> None:
    storage.write_csv(
        "activities_metrics.csv",
        pd.DataFrame(
            [
                {
                    "activityId": "act-1",
                    "athleteId": "ath-1",
                    "startDate": "2025-01-01",
                    "category": "RUN",
                    "hrSpeedShift": 0,
                },
                {
                    "activityId": "act-2",
                    "athleteId": "ath-1",
                    "startDate": "2025-01-08",
                    "category": "RIDE",
                    "hrSpeedShift": 0,
                },
            ]
        ),
    )


def _apply_borders_payload(storage: CsvStorage, activity_id: str, payload: dict[str, object]) -> None:
    metrics_df = storage.read_csv("activities_metrics.csv")
    if metrics_df.empty or "activityId" not in metrics_df.columns:
        return
    mask = metrics_df["activityId"].astype(str) == str(activity_id)
    for key, value in payload.items():
        if key not in metrics_df.columns:
            metrics_df[key] = pd.Series(dtype="object")
        metrics_df.loc[mask, key] = value
    storage.write_csv("activities_metrics.csv", metrics_df)


def test_harmonize_borders_backfills_missing_and_zone_count(tmp_path):
    cfg = _build_cfg(tmp_path)
    storage = CsvStorage(cfg.data_dir)
    ts_service = TimeseriesService(cfg)
    service = HrZonesService(storage=storage, ts_service=ts_service)

    storage.write_csv(
        "activities_metrics.csv",
        pd.DataFrame(
            [
                {
                    "activityId": "act-old",
                    "athleteId": "ath-1",
                    "startDate": "2026-02-20",
                    "category": "RUN",
                    "hrSpeedShift": 0,
                },
                {
                    "activityId": "act-ref",
                    "athleteId": "ath-1",
                    "startDate": "2026-02-22",
                    "category": "TRAIL_RUN",
                    "hrSpeedShift": 0,
                    "hrZone_z1_upper": 139.0,
                    "hrZone_z2_upper": 149.0,
                    "hrZone_z3_upper": 159.0,
                    "hrZone_z4_upper": 170.0,
                    "hrZone_zone_count": 5,
                },
                {
                    "activityId": "act-new",
                    "athleteId": "ath-1",
                    "startDate": "2026-02-26",
                    "category": "RUN",
                    "hrSpeedShift": 0,
                    "hrZone_z1_upper": 143.0,
                    "hrZone_z2_upper": 157.0,
                    "hrZone_z3_upper": 170.0,
                    "hrZone_zone_count": 4,
                },
            ]
        ),
    )

    updated = service.harmonize_borders(athlete_id="ath-1")
    assert updated >= 2

    metrics_df = storage.read_csv("activities_metrics.csv")
    metrics_df = metrics_df[metrics_df["athleteId"].astype(str) == "ath-1"].copy()
    assert not metrics_df.empty

    for _, row in metrics_df.iterrows():
        assert int(pd.to_numeric(pd.Series([row.get("hrZone_zone_count")]), errors="coerce").iloc[0]) == 5
        assert float(row["hrZone_z1_upper"]) == 139.0
        assert float(row["hrZone_z2_upper"]) == 149.0
        assert float(row["hrZone_z3_upper"]) == 159.0
        assert float(row["hrZone_z4_upper"]) == 170.0


def test_backfill_from_date_harmonizes_previous_rows(tmp_path):
    cfg = _build_cfg(tmp_path)
    storage = CsvStorage(cfg.data_dir)
    ts_service = TimeseriesService(cfg)
    service = HrZonesService(storage=storage, ts_service=ts_service)

    _write_activity_timeseries(cfg, "act-ref")
    storage.write_csv(
        "activities_metrics.csv",
        pd.DataFrame(
            [
                {
                    "activityId": "act-old",
                    "athleteId": "ath-1",
                    "startDate": "2026-02-20",
                    "category": "RUN",
                    "hrSpeedShift": 0,
                },
                {
                    "activityId": "act-ref",
                    "athleteId": "ath-1",
                    "startDate": "2026-02-22",
                    "category": "RUN",
                    "hrSpeedShift": 0,
                },
            ]
        ),
    )

    updated = service.backfill_borders_from_date(
        athlete_id="ath-1",
        from_date=dt.date(2026, 2, 22),
    )
    assert updated >= 1

    metrics_df = storage.read_csv("activities_metrics.csv")
    old_row = metrics_df[metrics_df["activityId"].astype(str) == "act-old"].iloc[0]
    assert pd.notna(pd.to_numeric(pd.Series([old_row.get("hrZone_z1_upper")]), errors="coerce").iloc[0])
    assert pd.notna(pd.to_numeric(pd.Series([old_row.get("hrZone_zone_count")]), errors="coerce").iloc[0])
