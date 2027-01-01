"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Tests for pacer service.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modules.activities.charts import build_elevation_option
from modules.race_pacing.charts import build_pacer_elevation_option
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


def _synthetic_course_df(specs: list[tuple[str, float, float]]) -> pd.DataFrame:
    """Build a time-invariant preprocessed GPX course DataFrame.

    Each spec is (kind, dist_km, delta_elev_m).
    """
    dists = []
    elevs = []
    cur_d = 0.0
    cur_e = 500.0
    for _kind, d_km, de_m in specs:
        n = max(10, int(d_km * 100))
        d_seg = np.linspace(cur_d, cur_d + d_km, n, endpoint=False)
        e_seg = np.linspace(cur_e, cur_e + de_m, n, endpoint=False)
        dists.append(d_seg)
        elevs.append(e_seg)
        cur_d += d_km
        cur_e += de_m
    dists.append(np.array([cur_d]))
    elevs.append(np.array([cur_e]))
    d_arr = np.concatenate(dists)
    e_arr = np.concatenate(elevs)
    return pd.DataFrame(
        {
            "cumulated_distance": d_arr,
            "elevationM": e_arr,
            "lat": 45.0 + d_arr / 111.32,
            "lon": np.full(len(d_arr), 5.8),
        }
    )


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


def test_segment_course_uses_unified_macro_engine_contiguous_with_aid_stations(pacer_service: PacerService):
    """Flat + macro climb (with minor dip) + descent + flat must partition contiguously with aid splits."""
    course = _synthetic_course_df(
        [
            ("flat", 2.0, 0.0),
            ("climb", 2.0, 240.0),
            ("dip", 0.2, -20.0),  # minor dip inside 500 m climb -> absorbed
            ("climb", 2.0, 280.0),
            ("descent", 4.0, -500.0),
            ("flat", 2.0, 0.0),
        ]
    )
    segs = pacer_service.segment_course(course, aid_stations_km=[])
    assert not segs.empty
    # Expect flat -> climb -> descent -> flat (4 clean segments, zero micro-fragmentation)
    assert len(segs) == 4, (
        f"Expected 4 clean segments, got {len(segs)}:\n{segs[['type', 'startKm', 'endKm', 'elevGainM']]}"
    )
    assert segs["type"].iloc[0] == "flat"
    assert segs["type"].iloc[1] in ("run_up", "steep_up")
    assert segs["type"].iloc[2] in ("down", "steep_down")
    assert segs["type"].iloc[3] == "flat"
    # Contiguous [0 .. 12.2 km] and accurate D+
    assert segs["startKm"].iloc[0] == pytest.approx(0.0, abs=0.02)
    assert segs["endKm"].iloc[-1] == pytest.approx(12.2, abs=0.02)
    for i in range(len(segs) - 1):
        assert segs["endKm"].iloc[i] == pytest.approx(segs["startKm"].iloc[i + 1], abs=0.01)
    assert 500.0 <= segs["elevGainM"].sum() <= 535.0

    # With aid stations at 4.0 km and 8.5 km -> splits cleanly without micro-slivers
    segs_aid = pacer_service.segment_course(course, aid_stations_km=[4.0, 8.5])
    assert len(segs_aid) == 6
    assert segs_aid["isAidSplit"].any()
    boundaries = set(segs_aid["startKm"].round(1)).union(set(segs_aid["endKm"].round(1)))
    assert 4.0 in boundaries and 8.5 in boundaries


def test_segment_course_flat_route_returns_single_flat_segment(pacer_service: PacerService):
    course = _synthetic_course_df([("flat", 10.0, 2.0)])
    segs = pacer_service.segment_course(course, aid_stations_km=[])
    assert len(segs) == 1
    assert segs["type"].iloc[0] == "flat"
    assert segs["distanceKm"].iloc[0] == pytest.approx(10.0, abs=0.05)


def test_pacer_and_activity_elevation_charts_include_segment_bands_and_valid_json(pacer_service: PacerService):
    course = _synthetic_course_df(
        [
            ("flat", 1.5, 0.0),
            ("climb", 3.0, 360.0),
            ("descent", 3.0, -360.0),
            ("flat", 1.5, 0.0),
        ]
    )
    segs = pacer_service.segment_course(course, aid_stations_km=[4.5])
    pacer_opt = build_pacer_elevation_option(course, segments_df=segs, aid_stations_km=[4.5])
    json.dumps(pacer_opt, allow_nan=False)
    assert pacer_opt["tooltip"]["confine"] is True
    assert pacer_opt["grid"]["containLabel"] is True
    assert "markArea" in pacer_opt["series"][0]
    assert "markLine" in pacer_opt["series"][0]

    act_opt = build_elevation_option(course, sport="TRAIL_RUN")
    json.dumps(act_opt, allow_nan=False)
    assert act_opt["tooltip"]["confine"] is True
    assert act_opt["grid"]["containLabel"] is True
    assert "markArea" in act_opt["series"][0]
    assert "montée" in act_opt["title"]["text"]
