"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Unit tests for reusable performance analytics helpers in
services/performance_analytics.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from services.performance_analytics import (
    add_hr_reserve,
    add_in_activity_trimp_features,
    altitude_factor,
    apply_segment_exclusion,
    apply_trail_gap_multipliers,
    attach_previous_daily_features,
    compute_ctl_atl_tsb,
    compute_redi_load_features,
    ctl_readiness_factor,
    estimate_hrr_duration_envelope,
    estimate_hrr_duration_power_law,
    ewma_from_tau,
    exponential_decay_factor,
    gap_factor,
    gps_technicality_index,
    hrr_for_duration_power_law,
    linear_decay_factor,
    max_duration_for_hrr,
    max_duration_for_hrr_power_law,
    minetti_running_cost,
    prepare_raw_timeseries_for_segments,
    route_segments_from_points,
    segment_timeseries,
    select_best_constant_hrr,
    simulate_constant_hrr_route,
    speed_vs_hrr_curve,
    sweep_constant_hrr_route,
    terrain_family,
    trail_gap_multiplier,
)


def test_load_pmc_and_redi_features_attach_strictly_previous_day() -> None:
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2025-05-01", periods=10, freq="D").strftime("%Y-%m-%d"),
            "trimp": [40.0, 50.0, 0.0, 80.0, 60.0, 20.0, 90.0, 0.0, 45.0, 70.0],
        }
    )

    ewma = ewma_from_tau(daily["trimp"].tolist(), tau_days=7.0)
    assert len(ewma) == 10
    assert ewma[0] == pytest.approx(40.0)

    pmc = compute_ctl_atl_tsb(daily, load_col="trimp")
    assert {"ctl", "atl", "tsb"}.issubset(pmc.columns)
    assert pmc["tsb"].iloc[-1] == pytest.approx(pmc["ctl"].iloc[-1] - pmc["atl"].iloc[-1])

    readiness = ctl_readiness_factor(
        ctl=float(pmc["ctl"].iloc[-1]),
        tsb=float(pmc["tsb"].iloc[-1]),
        ctl_reference=float(pmc["ctl"].mean()),
    )
    assert 0.9 <= readiness <= 1.08

    redi = compute_redi_load_features(daily, load_col="trimp")
    assert {"trimpRediSlow", "trimpRediFast", "trimpRediBalance"}.issubset(redi.columns)

    activities = pd.DataFrame(
        {"activityId": ["a1", "a2"], "startDate": ["2025-05-01", "2025-05-05"]}
    )
    merged = attach_previous_daily_features(activities, pmc, feature_cols=["ctl", "atl", "tsb"])
    assert pd.isna(merged.loc[0, "ctl"])
    assert merged.loc[1, "ctl"] == pytest.approx(pmc.loc[3, "ctl"])


def test_hrr_duration_envelope_and_power_law() -> None:
    activities = pd.DataFrame(
        {
            "activityId": [f"a{i}" for i in range(10)],
            "category": ["TRAIL_RUN"] * 10,
            "avgHr": [172, 168, 165, 160, 156, 152, 148, 145, 140, 136],
            "movingSec": [1200, 1800, 2400, 3600, 5400, 7200, 10800, 14400, 18000, 21600],
        }
    )

    with_hrr = add_hr_reserve(activities, hr_rest=50.0, hr_max=190.0)
    assert "hrReserveRatio" in with_hrr.columns
    assert with_hrr["hrReserveRatio"].between(0.0, 1.0).all()

    envelope = estimate_hrr_duration_envelope(
        activities, hr_rest=50.0, hr_max=190.0, bin_width=0.05
    )
    assert not envelope.empty
    assert max_duration_for_hrr(0.75, envelope) > 0

    params, binned = estimate_hrr_duration_power_law(
        activities,
        duration_windows_min=[20, 45, 90, 180, 360],
        hr_rest=50.0,
        hr_max=190.0,
        min_activity_count=1,
    )
    assert not binned.empty
    hrr_1h = hrr_for_duration_power_law(3600.0, params)
    hrr_4h = hrr_for_duration_power_law(14400.0, params)
    assert hrr_1h >= hrr_4h
    assert max_duration_for_hrr_power_law(hrr_4h, params) >= max_duration_for_hrr_power_law(
        hrr_1h, params
    )


def test_minetti_gap_altitude_and_speed_vs_hrr_curve() -> None:
    assert minetti_running_cost(0.0) == pytest.approx(3.6)
    assert gap_factor(0.0) == pytest.approx(1.0)
    assert gap_factor(0.15) > 1.0
    assert altitude_factor(0.0) == pytest.approx(1.0)
    assert altitude_factor(2500.0) < 1.0

    mult = trail_gap_multiplier(0.20, climb_scale=1.15)
    assert mult > 1.0
    scaled = apply_trail_gap_multipliers(
        np.array([1.0, 2.0]), np.array([0.0, 0.20]), climb_scale=1.15
    )
    assert scaled[0] == pytest.approx(1.0)
    assert scaled[1] > 2.0

    curve = speed_vs_hrr_curve(
        hrr_values=[0.6, 0.75, 0.9],
        v_anchor_kmh=14.0,
        alpha=0.8,
        avg_grade=0.05,
        mean_altitude_m=1000.0,
    )
    assert len(curve) == 3
    assert curve["speedKmh"].is_monotonic_increasing


def test_segmentation_technicality_exclusion_and_route_segments() -> None:
    n = 120
    timestamps = pd.date_range("2025-07-10T07:00:00Z", periods=n, freq="5s")
    lat = 45.1 + np.linspace(0.0, 0.015, n)
    lon = 5.9 + np.sin(np.linspace(0.0, 6.0, n)) * 0.0002
    elev = 1000.0 + np.linspace(0.0, 120.0, n)
    raw = pd.DataFrame(
        {
            "timestamp": timestamps.astype(str),
            "lat": lat,
            "lon": lon,
            "elevationM": elev,
            "hr": np.linspace(135.0, 160.0, n),
        }
    )

    tech = gps_technicality_index(lat.tolist(), lon.tolist())
    assert tech >= 0.0

    prepared = prepare_raw_timeseries_for_segments(raw)
    assert not prepared.empty
    segments = segment_timeseries(prepared, segment_km=0.5, hr_rest=50.0, hr_max=190.0)
    assert len(segments) >= 2
    assert terrain_family(0.15) != terrain_family(-0.15)

    flagged = apply_segment_exclusion(segments, enabled=True)
    assert {"isFitEligible", "exclusionReason"}.issubset(flagged.columns)

    with_trimp = add_in_activity_trimp_features(segments.assign(activityId="act-1"))
    assert {"segmentTrimp", "cumTrimpBefore", "decayedTrimpBefore"}.issubset(with_trimp.columns)
    assert with_trimp["cumTrimpBefore"].iloc[0] == pytest.approx(0.0)

    assert linear_decay_factor(0.5, 0.2) == pytest.approx(1.1)
    assert exponential_decay_factor(0.5, 0.4) == pytest.approx(np.exp(0.2))

    route_segs = route_segments_from_points(raw[["lat", "lon", "elevationM"]], segment_km=0.5)
    assert not route_segs.empty


def test_constant_hrr_route_simulation_and_sweep() -> None:
    route_segments = pd.DataFrame(
        {
            "segmentIndex": [0, 1, 2, 3],
            "startKm": [0.0, 1.0, 2.0, 3.0],
            "endKm": [1.0, 2.0, 3.0, 4.0],
            "distanceKm": [1.0, 1.0, 1.0, 1.0],
            "avgGrade": [0.10, 0.05, -0.05, 0.0],
            "meanAltitudeM": [1100.0, 1200.0, 1150.0, 1100.0],
            "elevGainM": [100.0, 50.0, 0.0, 0.0],
            "elevLossM": [0.0, 0.0, 50.0, 0.0],
        }
    )

    sim = simulate_constant_hrr_route(
        route_segments,
        hrr=0.75,
        v_anchor_kmh=13.5,
        alpha=0.85,
        fatigue_coef=0.02,
    )
    assert len(sim) == 4
    assert (sim["predictedTimeSec"] > 0).all()

    sweep = sweep_constant_hrr_route(
        route_segments,
        hrr_values=[0.65, 0.75, 0.85],
        v_anchor_kmh=13.5,
        alpha=0.85,
        fatigue_coef=0.02,
    )
    assert len(sweep) == 3
    best = select_best_constant_hrr(sweep)
    assert float(best["predictedTimeSec"]) > 0
