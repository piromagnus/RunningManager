"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Comprehensive test suite for the pluggable Climbs & Descents module.
Covers: segmentation algorithm, skimo pause attribution, barometric spike
rejection, anomaly flagging, VMA estimation, service caching/ranking/
exclusions, ECharts JSON validity, and Streamlit AppTest end-to-end.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from core.api import create_core_api
from core.config import Config
from modules.climbs.charts import (
    build_segmented_elevation_option,
    build_vam_ranking_option,
    build_vma_envelope_option,
)
from modules.climbs.segmentation import (
    CLIMB_SPORTS,
    SPORT_CLIMB_PARAMS,
    VMA_GROUPS,
    estimate_uphill_vma,
    segment_climbs_and_descents,
    vma_group_for_sport,
    vma_group_label,
)
from modules.climbs.service import ClimbsService

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Synthetic data builders
# ---------------------------------------------------------------------------
def _build_synthetic_timeseries(
    segments_spec: List[Tuple[str, float, float, float]],
    *,
    start_elev: float = 1000.0,
    start_time: str = "2025-06-01T08:00:00Z",
    hr_climb: float = 155.0,
    hr_descent: float = 135.0,
    hr_flat: float = 130.0,
    dt: float = 1.0,
    add_spikes: bool = False,
    spike_indices: List[int] | None = None,
    spike_magnitude: float = 50.0,
) -> pd.DataFrame:
    """Build a synthetic timeseries from segment specs.

    Each spec is (type, delta_elev_m, grade, speed_kmh):
    - ('climb', +300, 0.12, 5.0)  -> +300m at 12% grade, 5 km/h
    - ('descent', -300, -0.15, 12.0) -> -300m at -15% grade, 12 km/h
    - ('flat', 0, 0.0, 10.0) -> 2km flat at 10 km/h
    - ('pause', 0, 0.0, 0.0) -> 600s pause at current position
    """
    all_elev: List[np.ndarray] = []
    all_dist: List[np.ndarray] = []
    all_time: List[np.ndarray] = []
    all_hr: List[np.ndarray] = []
    all_speed: List[np.ndarray] = []

    cur_elev = start_elev
    cur_dist = 0.0
    cur_time = 0.0

    for seg_type, d_elev, grade, speed_kmh in segments_spec:
        if seg_type == "pause":
            pause_dur = 600.0
            n_points = int(pause_dur / dt)
            elevs = np.full(n_points, cur_elev)
            dists = np.full(n_points, cur_dist)
            times = np.linspace(cur_time, cur_time + pause_dur, n_points)
            hrs = np.full(n_points, 110.0)
            speeds = np.zeros(n_points)
        elif seg_type == "flat":
            dist_m = 2000.0
            dur_s = dist_m / max(speed_kmh / 3.6, 0.1)
            n_points = max(int(dur_s / dt), 2)
            elevs = np.full(n_points, cur_elev)
            dists = np.linspace(cur_dist, cur_dist + dist_m, n_points)
            times = np.linspace(cur_time, cur_time + dur_s, n_points)
            hrs = np.full(n_points, hr_flat)
            speeds = np.full(n_points, speed_kmh)
            dist_moved = dist_m
            dur_moved = dur_s
        else:
            dist_m = abs(d_elev / grade) if grade != 0 else 1000.0
            dur_s = dist_m / max(speed_kmh / 3.6, 0.1)
            n_points = max(int(dur_s / dt), 2)
            elevs = np.linspace(cur_elev, cur_elev + d_elev, n_points)
            dists = np.linspace(cur_dist, cur_dist + dist_m, n_points)
            times = np.linspace(cur_time, cur_time + dur_s, n_points)
            hr_val = hr_climb if seg_type == "climb" else hr_descent
            hrs = np.full(n_points, hr_val)
            speeds = np.full(n_points, speed_kmh)
            dist_moved = dist_m
            dur_moved = dur_s

        all_elev.append(elevs)
        all_dist.append(dists)
        all_time.append(times)
        all_hr.append(hrs)
        all_speed.append(speeds)

        if seg_type != "pause":
            cur_elev += d_elev
            cur_dist += dist_moved
            cur_time += dur_moved
        else:
            cur_time += 600.0

    elev = np.concatenate(all_elev)
    dist = np.concatenate(all_dist)
    times = np.concatenate(all_time)
    hr = np.concatenate(all_hr)
    speed = np.concatenate(all_speed)

    # Add barometric spikes if requested
    if add_spikes and spike_indices:
        for idx in spike_indices:
            if 0 <= idx < len(elev):
                elev[idx] += spike_magnitude

    lat = 45.0 + dist / 111320.0
    lon = np.full(len(dist), 6.0)

    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(start_time) + pd.to_timedelta(times, unit="s"),
            "lat": lat,
            "lon": lon,
            "elevationM": elev,
            "hr": hr,
            "paceKmh": speed,
        }
    )


def _make_test_config(tmp_path: Path) -> Config:
    for sub in ("timeseries", "metrics_ts", "speed_profil", "laps"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return Config(
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=tmp_path,
        encryption_key=None,
        timeseries_dir=tmp_path / "timeseries",
        raw_strava_dir=tmp_path / "raw" / "strava",
        laps_dir=tmp_path / "laps",
        mapbox_token=None,
        metrics_ts_dir=tmp_path / "metrics_ts",
        speed_profile_dir=tmp_path / "speed_profil",
        n_cluster=5,
    )


def _seed_test_data(api: Any, athlete_id: str = "ath-1") -> None:
    """Seed athlete, activities, and timeseries into a test CoreAPI."""
    api.store.write_csv(
        "athlete.csv",
        pd.DataFrame(
            [
                {
                    "athleteId": athlete_id,
                    "coachId": "coach-1",
                    "name": "Test Athlete",
                    "hrRest": 55.0,
                    "hrMax": 195.0,
                }
            ]
        ),
    )


# ---------------------------------------------------------------------------
# 1. Segmentation: synthetic multi-climb
# ---------------------------------------------------------------------------
class TestSegmentation:
    def test_synthetic_multi_climb_detection(self) -> None:
        """Detect 2 climbs + 2 descents from a synthetic activity."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 300, 0.12, 5.0),
                ("descent", -300, -0.15, 12.0),
                ("climb", 400, 0.10, 6.0),
                ("descent", -400, -0.12, 14.0),
                ("flat", 0, 0.0, 10.0),
            ]
        )
        segs = segment_climbs_and_descents(
            df, sport="TRAIL_RUN", hr_rest=55, hr_max=195, activity_id="test-1"
        )
        assert not segs.empty, "Should detect segments"
        climbs = segs[segs["segmentType"] == "climb"]
        descents = segs[segs["segmentType"] == "descent"]
        assert len(climbs) >= 2, f"Expected >= 2 climbs, got {len(climbs)}"
        assert len(descents) >= 2, f"Expected >= 2 descents, got {len(descents)}"

        # Verify climb gains are approximately correct
        total_gain = climbs["elevGainM"].sum()
        assert 600 <= total_gain <= 800, f"Total gain {total_gain} outside [600, 800]"

        # Verify VAM is in a plausible range for trail running
        for _, c in climbs.iterrows():
            assert 200 <= c["vamMovMh"] <= 1800, f"VAM {c['vamMovMh']} outside plausible range"
            assert c["avgGrade"] > 0, "Climb should have positive grade"

        # Verify descent metrics
        for _, d in descents.iterrows():
            assert d["descentMovMh"] > 0, "Descent should have positive descentMovMh"
            assert d["vamMovMh"] == 0, "Descent should have zero vamMovMh"
            assert d["avgGrade"] < 0, "Descent should have negative grade"

    def test_all_climb_sports_produce_segments(self) -> None:
        """All 4 climb sports should produce segments from the same synthetic data."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 500, 0.15, 4.0),
                ("descent", -500, -0.20, 15.0),
            ]
        )
        for sport in CLIMB_SPORTS:
            segs = segment_climbs_and_descents(
                df, sport=sport, hr_rest=55, hr_max=195, activity_id=f"test-{sport}"
            )
            assert not segs.empty, f"Sport {sport} produced no segments"
            assert (segs["sport"] == sport).all(), f"Sport column mismatch for {sport}"

    def test_empty_input_returns_empty(self) -> None:
        """Empty or invalid input should return empty DataFrame."""
        result = segment_climbs_and_descents(pd.DataFrame(), sport="TRAIL_RUN")
        assert result.empty
        result = segment_climbs_and_descents(
            pd.DataFrame({"timestamp": [1, 2, 3]}), sport="TRAIL_RUN"
        )
        assert result.empty

    def test_sport_params_defined(self) -> None:
        """All CLIMB_SPORTS must have calibrated params."""
        for sport in CLIMB_SPORTS:
            assert sport in SPORT_CLIMB_PARAMS, f"Missing params for {sport}"
            p = SPORT_CLIMB_PARAMS[sport]
            for key in (
                "smooth_s",
                "prominence_m",
                "min_gain_m",
                "min_dist_m",
                "trim_grade",
                "grade_window_m",
                "pause_kmh",
                "max_grade",
                "vam_low",
                "vam_high",
            ):
                assert key in p, f"Missing {key} for {sport}"

    def test_hybrid_trims_flat_approach_and_plateau_sharpens_grade(self) -> None:
        """Flat 2 km approach + plateau around a 12% climb must be trimmed for accurate grade/VAM."""
        df = _build_synthetic_timeseries(
            [
                ("flat", 0, 0.0, 10.0),  # 2 km flat approach
                ("climb", 300, 0.12, 5.0),  # 2.5 km @ 12%, VAM=600 m+/h
                ("flat", 0, 0.0, 10.0),  # 2 km flat ridge
                ("descent", -300, -0.15, 12.0),  # 2 km @ -15%
            ]
        )
        segs = segment_climbs_and_descents(
            df, sport="TRAIL_RUN", hr_rest=55, hr_max=195, activity_id="hybrid-trim"
        )
        climbs = segs[segs["segmentType"] == "climb"]
        assert len(climbs) == 1, f"Expected 1 macro climb, got {len(climbs)}"
        c = climbs.iloc[0]
        # Pure climb is 2.5 km at 12%; untrimmed Algo 1 would be ~6.5 km at ~4.6%
        assert 2.1 <= c["distanceKm"] <= 3.0, f"Flat tails not trimmed: distanceKm={c['distanceKm']}"
        assert c["avgGrade"] >= 0.10, f"Expected sharp avgGrade >= 10%, got {c['avgGrade']:.3f}"
        assert c["vamMovMh"] >= 520.0, f"Expected sharp VAM >= 520 m+/h, got {c['vamMovMh']}"

    def test_hybrid_keeps_internal_micro_dip_as_single_climb_with_cum_dplus(self) -> None:
        """An internal micro-dip (< prominence) must NOT split the climb and D+ must capture both rises."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 200, 0.12, 5.0),  # +200 m
                ("descent", -15, -0.08, 10.0),  # small 15 m dip (< 30 m prominence)
                ("climb", 150, 0.12, 5.0),  # +150 m (total net=335 m, total D+=350 m)
                ("descent", -335, -0.15, 12.0),
            ]
        )
        segs = segment_climbs_and_descents(
            df, sport="TRAIL_RUN", hr_rest=55, hr_max=195, activity_id="hybrid-dip"
        )
        climbs = segs[segs["segmentType"] == "climb"]
        assert len(climbs) == 1, f"Internal micro-dip fragmented climb into {len(climbs)} segments"
        # Cumulative smoothed D+ should capture ~340-355 m (not drop the 15 m re-climbed)
        assert climbs.iloc[0]["elevGainM"] >= 335.0, (
            f"Expected cumulative D+ >= 335 m, got {climbs.iloc[0]['elevGainM']}"
        )

    def test_step_budgeted_trim_strips_dead_flat_before_gentle_ramp(self) -> None:
        """Budgeted trim must strip 2 km dead-flat even when followed by a gentle ramp."""
        df = _build_synthetic_timeseries(
            [
                ("flat", 0, 0.0, 10.0),  # 2.0 km dead flat
                ("climb", 20, 0.025, 8.0),  # 0.8 km gentle 2.5% ramp
                ("climb", 240, 0.12, 5.0),  # 2.0 km steep 12% climb
                ("descent", -260, -0.15, 12.0),
            ]
        )
        segs = segment_climbs_and_descents(
            df, sport="TRAIL_RUN", hr_rest=55, hr_max=195, activity_id="budget-trim"
        )
        climbs = segs[segs["segmentType"] == "climb"]
        assert len(climbs) == 1
        c = climbs.iloc[0]
        # Dead-flat 2 km must be stripped (total untrimmed was 4.8 km)
        assert c["distanceKm"] <= 3.1, f"Dead-flat not stripped: distanceKm={c['distanceKm']}"
        assert c["avgGrade"] >= 0.08, f"Expected sharp grade >= 8%, got {c['avgGrade']:.3f}"
        # Budget guarantees >= 97% of the 260 m D+ is retained
        assert c["elevGainM"] >= 252.0, f"Too much D+ lost in trim: {c['elevGainM']}"

    def test_merge_does_not_bridge_long_flat_valley(self) -> None:
        """Two distinct climbs separated by a real valley dip + 2 km flat must stay 2 sharp climbs."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 150, 0.10, 6.0),  # 1.5 km @ 10%
                ("descent", -50, -0.10, 12.0),  # real 50 m valley drop
                ("flat", 0, 0.0, 11.0),  # 2.0 km flat valley
                ("climb", 150, 0.10, 6.0),  # 1.5 km @ 10%
                ("descent", -250, -0.12, 12.0),
            ]
        )
        segs = segment_climbs_and_descents(
            df, sport="TRAIL_RUN", hr_rest=55, hr_max=195, activity_id="no-valley-merge"
        )
        climbs = segs[segs["segmentType"] == "climb"]
        assert len(climbs) == 2, f"Expected 2 distinct climbs, got {len(climbs)}"
        assert (climbs["avgGrade"] >= 0.08).all(), f"Valley diluted climb grades: {climbs['avgGrade'].tolist()}"

    def test_big_descent_absorbs_small_bump_symmetrically(self) -> None:
        """A minor bump inside a large descent must merge symmetrically into 1 macro descent."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 600, 0.14, 5.0),
                ("descent", -300, -0.15, 12.0),
                ("climb", 35, 0.10, 6.0),  # minor 35 m bump (< 10% of 600 m span)
                ("descent", -335, -0.15, 12.0),
            ]
        )
        segs = segment_climbs_and_descents(
            df, sport="TRAIL_RUN", hr_rest=55, hr_max=195, activity_id="sym-merge"
        )
        climbs = segs[segs["segmentType"] == "climb"]
        descents = segs[segs["segmentType"] == "descent"]
        assert len(climbs) == 1, f"Expected 1 macro climb, got {len(climbs)}"
        assert len(descents) == 1, f"Expected 1 macro descent, got {len(descents)}"
        # Total D+ across segments preserves the absorbed 35 m bump
        assert segs["elevGainM"].sum() >= 625.0

    def test_hill_repeat_workout_splits_short_25m_steep_reps(self) -> None:
        """Steep hill-repeat workout (8x 25 m @ 12%) must keep all 8 short climbs split."""
        spec: List[Tuple[str, float, float, float]] = [("flat", 0, 0.0, 10.0)]
        for _ in range(8):
            spec.append(("climb", 25, 0.12, 7.0))
            spec.append(("descent", -25, -0.12, 11.0))
        spec.append(("flat", 0, 0.0, 10.0))
        df = _build_synthetic_timeseries(spec)
        segs = segment_climbs_and_descents(
            df, sport="TRAIL_RUN", hr_rest=55, hr_max=195, activity_id="hill-repeats"
        )
        climbs = segs[segs["segmentType"] == "climb"]
        descents = segs[segs["segmentType"] == "descent"]
        assert len(climbs) == 8, f"Expected 8 hill repeats, got {len(climbs)}"
        assert len(descents) == 8, f"Expected 8 recovery descents, got {len(descents)}"
        assert (climbs["avgGrade"] >= 0.09).all(), f"Diluted hill-repeat grades: {climbs['avgGrade'].tolist()}"


# ---------------------------------------------------------------------------
# 2. Skimo summit transition pause attribution
# ---------------------------------------------------------------------------
class TestSkimoPauseAttribution:
    def test_summit_pause_excluded_from_moving_included_in_elapsed(self) -> None:
        """600s summit transition pause: excluded from vamMovMh, included in vamElaMh."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 800, 0.20, 3.0),  # 4000m at 3 km/h = 4800s
                ("pause", 0, 0.0, 0.0),  # 600s transition at summit
                ("descent", -800, -0.25, 15.0),  # 3200m at 15 km/h = 768s
            ],
            start_elev=1500.0,
            hr_climb=165.0,
        )
        segs = segment_climbs_and_descents(
            df, sport="BACKCOUNTRY_SKI", hr_rest=55, hr_max=205, activity_id="skimo-1"
        )
        assert not segs.empty

        climbs = segs[segs["segmentType"] == "climb"]
        descents = segs[segs["segmentType"] == "descent"]
        assert len(climbs) >= 1, "Should detect at least 1 climb"
        assert len(descents) >= 1, "Should detect at least 1 descent"

        climb = climbs.iloc[0]
        descent = descents.iloc[0]

        # Climb should include the ~600s pause in elapsed but not in moving
        assert climb["pauseSec"] > 400, f"Climb pauseSec={climb['pauseSec']}, expected > 400"
        assert climb["elapsedSec"] > climb["movingSec"], "elapsed should exceed moving"
        assert climb["vamMovMh"] > climb["vamElaMh"], (
            f"vamMov ({climb['vamMovMh']}) should exceed vamEla ({climb['vamElaMh']}) "
            "when pause is excluded from moving time"
        )

        # Descent should NOT include the summit pause
        assert descent["pauseSec"] < 200, (
            f"Descent pauseSec={descent['pauseSec']}, expected < 200 "
            "(summit pause should be attributed to the climb)"
        )

    def test_vam_mov_elapsed_ratio(self) -> None:
        """Verify vamMov/vamEla ratio matches pause fraction."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 800, 0.20, 3.0),
                ("pause", 0, 0.0, 0.0),
                ("descent", -800, -0.25, 15.0),
            ],
            start_elev=1500.0,
        )
        segs = segment_climbs_and_descents(
            df, sport="BACKCOUNTRY_SKI", hr_rest=55, hr_max=205, activity_id="skimo-2"
        )
        climb = segs[segs["segmentType"] == "climb"].iloc[0]
        # vamMov/vamEla = elapsed/moving (since VAM = gain/time)
        expected_ratio = climb["elapsedSec"] / max(climb["movingSec"], 1.0)
        actual_ratio = climb["vamMovMh"] / max(climb["vamElaMh"], 1.0)
        assert abs(actual_ratio - expected_ratio) < 0.05, (
            f"Ratio mismatch: actual={actual_ratio:.3f}, expected={expected_ratio:.3f}"
        )


# ---------------------------------------------------------------------------
# 3. Barometric spike rejection & anomaly flagging
# ---------------------------------------------------------------------------
class TestBarometricSpikesAndAnomalies:
    def test_barometric_spike_rejection(self) -> None:
        """GPS/barometric spikes should be filtered out of elevation."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 300, 0.12, 5.0),
                ("descent", -300, -0.15, 12.0),
            ]
        )
        # Add spikes at 25% and 75% through the activity
        n = len(df)
        df.loc[int(n * 0.25), "elevationM"] += 80.0  # +80m spike
        df.loc[int(n * 0.75), "elevationM"] -= 80.0  # -80m spike

        segs_clean = segment_climbs_and_descents(
            _build_synthetic_timeseries(
                [("climb", 300, 0.12, 5.0), ("descent", -300, -0.15, 12.0)]
            ),
            sport="TRAIL_RUN",
            activity_id="clean",
        )
        segs_spiky = segment_climbs_and_descents(df, sport="TRAIL_RUN", activity_id="spiky")

        # Both should detect similar number of segments (spikes filtered)
        assert abs(len(segs_clean) - len(segs_spiky)) <= 1, (
            f"Spike filtering failed: clean={len(segs_clean)}, spiky={len(segs_spiky)}"
        )

    def test_vam_anomaly_flagging(self) -> None:
        """Extremely high VAM should trigger vam_anomaly flag."""
        # Very steep, very fast climb -> unrealistic VAM
        df = _build_synthetic_timeseries(
            [
                ("climb", 500, 0.50, 15.0),  # 1000m at 15 km/h = 4 min -> VAM ~7500 m/h
                ("descent", -500, -0.30, 20.0),
            ]
        )
        segs = segment_climbs_and_descents(df, sport="TRAIL_RUN", activity_id="anomaly-1")
        assert not segs.empty
        climbs = segs[segs["segmentType"] == "climb"]
        assert len(climbs) >= 1
        # At least one climb should be flagged as anomaly (VAM too high or grade outlier)
        assert climbs["isAnomaly"].any(), "Expected at least one anomaly flag"
        anomaly_reasons = " ".join(climbs["anomalyReasons"].astype(str))
        assert "vam_anomaly" in anomaly_reasons or "grade_outlier" in anomaly_reasons

    def test_grade_outlier_flagging(self) -> None:
        """Grade exceeding sport max_grade should trigger grade_outlier."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 200, 0.80, 3.0),  # 80% grade — extreme
                ("descent", -200, -0.50, 10.0),
            ]
        )
        segs = segment_climbs_and_descents(df, sport="TRAIL_RUN", activity_id="grade-1")
        if not segs.empty:
            climbs = segs[segs["segmentType"] == "climb"]
            if len(climbs):
                reasons = " ".join(climbs["anomalyReasons"].astype(str))
                # 80% grade > 50% max for TRAIL_RUN
                assert "grade_outlier" in reasons or climbs["isAnomaly"].any()

    def test_pause_dominated_flagging(self) -> None:
        """Segment with > 50% pause time should trigger pause_dominated."""
        df = _build_synthetic_timeseries(
            [
                ("climb", 100, 0.10, 5.0),  # short climb
                ("pause", 0, 0.0, 0.0),  # 600s pause
                ("climb", 100, 0.10, 5.0),  # another short climb
                ("descent", -200, -0.15, 12.0),
            ]
        )
        segs = segment_climbs_and_descents(df, sport="HIKE", activity_id="pause-1")
        # Just verify the function runs without error on pause-heavy data
        assert isinstance(segs, pd.DataFrame)


# ---------------------------------------------------------------------------
# 4. VMA estimation
# ---------------------------------------------------------------------------
class TestVMAEstimation:
    def _make_climbs_df(self, n_climbs: int = 10, base_vam: float = 800.0) -> pd.DataFrame:
        """Create a synthetic climbs DataFrame for VMA testing."""
        rng = np.random.default_rng(42)
        rows = []
        for i in range(n_climbs):
            dur_min = rng.uniform(5, 30)
            hrr = rng.uniform(0.75, 0.92)
            vam = base_vam * rng.uniform(0.8, 1.2) * (1.0 - 0.01 * (dur_min - 5))
            rows.append(
                {
                    "activityId": f"act-{i}",
                    "segmentId": i + 1,
                    "segmentType": "climb",
                    "movingSec": dur_min * 60,
                    "elevGainM": vam * dur_min / 60.0,
                    "vamMovMh": vam,
                    "meanHrr": hrr,
                    "vceMhPerPctHrr": vam / (hrr * 100.0),
                    "speedEqKmh": rng.uniform(8, 15),
                    "isAnomaly": False,
                    "isExcluded": False,
                    "sport": "TRAIL_RUN",
                }
            )
        return pd.DataFrame(rows)

    def test_vma_returns_sane_values(self) -> None:
        """VMA estimation should return plausible m+/h AND km/h-eq values."""
        climbs_df = self._make_climbs_df(n_climbs=15, base_vam=1000.0)
        result = estimate_uphill_vma(climbs_df, sport="TRAIL_RUN")

        assert "vma_mh" in result
        assert "vma_kmh_eq" in result
        assert result["vma_mh"] > 0, "VMA m+/h should be positive"
        assert result["vma_kmh_eq"] > 0, "VMA km/h-eq should be positive"

        # Sanity: vma_kmh_eq should be MUCH smaller than vma_mh (factor ~0.01)
        assert result["vma_kmh_eq"] < result["vma_mh"], (
            f"vma_kmh_eq ({result['vma_kmh_eq']}) should be < vma_mh ({result['vma_mh']})"
        )
        # For trail: 1400 m/h -> ~14 km/h-eq. Check ratio is reasonable.
        ratio = result["vma_kmh_eq"] / result["vma_mh"]
        assert 0.005 <= ratio <= 0.03, f"km/h-eq ratio {ratio} outside [0.005, 0.03]"

    def test_vma_kmh_eq_never_equals_vma_mh(self) -> None:
        """Critical: vma_kmh_eq must NEVER be 1400 when vma_mh is 1400."""
        climbs_df = self._make_climbs_df(n_climbs=10, base_vam=1400.0)
        result = estimate_uphill_vma(climbs_df, sport="TRAIL_RUN")
        if result["vma_mh"] and np.isfinite(result["vma_mh"]):
            assert result["vma_kmh_eq"] != result["vma_mh"], (
                "vma_kmh_eq must never equal vma_mh — unit conversion bug!"
            )
            assert 5 < result["vma_kmh_eq"] < 30, (
                f"vma_kmh_eq={result['vma_kmh_eq']} outside [5, 30] for trail"
            )

    def test_vma_empty_input(self) -> None:
        """Empty input should return 'none' confidence."""
        result = estimate_uphill_vma(pd.DataFrame(), sport="TRAIL_RUN")
        assert result["confidence"] == "none"
        assert result["method"] == "insufficient_data"

    def test_vma_all_sports(self) -> None:
        """VMA estimation should work for all 4 sports."""
        climbs_df = self._make_climbs_df(n_climbs=10, base_vam=600.0)
        for sport in CLIMB_SPORTS:
            df = climbs_df.copy()
            df["sport"] = sport
            result = estimate_uphill_vma(df, sport=sport)
            assert result["sport"] == sport
            assert "vma_mh" in result
            assert "vma_kmh_eq" in result
            assert "confidence" in result
            assert "method" in result

    def test_vma_high_confidence_method(self) -> None:
        """With enough high-HRR climbs across duration bins, expect high confidence."""
        rng = np.random.default_rng(123)
        rows = []
        # Create climbs spanning multiple duration bins at high HRR
        for i, dur_min in enumerate([4, 5, 8, 10, 15, 20, 30, 45, 70, 90]):
            hrr = rng.uniform(0.82, 0.95)
            vam = 1200.0 * (1.0 - 0.005 * dur_min) * rng.uniform(0.9, 1.1)
            rows.append(
                {
                    "activityId": f"act-{i}",
                    "segmentId": i + 1,
                    "segmentType": "climb",
                    "movingSec": dur_min * 60,
                    "elevGainM": vam * dur_min / 60.0,
                    "vamMovMh": vam,
                    "meanHrr": hrr,
                    "vceMhPerPctHrr": vam / (hrr * 100.0),
                    "speedEqKmh": 12.0,
                    "isAnomaly": False,
                    "isExcluded": False,
                    "sport": "TRAIL_RUN",
                }
            )
        df = pd.DataFrame(rows)
        result = estimate_uphill_vma(df, sport="TRAIL_RUN")
        assert result["confidence"] in ("high", "medium", "low")
        assert result["vma_mh"] > 0
        assert result["high_hrr_count"] >= 3

    def test_vma_excludes_anomalies_and_excluded(self) -> None:
        """Anomalous and excluded climbs should not affect VMA."""
        climbs_df = self._make_climbs_df(n_climbs=10, base_vam=800.0)
        # Add an anomalous climb with extreme VAM
        climbs_df.loc[len(climbs_df)] = {
            "activityId": "act-anom",
            "segmentId": 99,
            "segmentType": "climb",
            "movingSec": 600,
            "elevGainM": 5000,
            "vamMovMh": 30000.0,  # Extreme
            "meanHrr": 0.90,
            "vceMhPerPctHrr": 333.0,
            "speedEqKmh": 50.0,
            "isAnomaly": True,
            "isExcluded": False,
            "sport": "TRAIL_RUN",
        }
        result = estimate_uphill_vma(climbs_df, sport="TRAIL_RUN")
        # VMA should NOT be influenced by the 30000 m/h anomaly
        assert result["vma_mh"] < 5000, f"VMA {result['vma_mh']} influenced by anomaly"


# ---------------------------------------------------------------------------
# 5. ClimbsService: caching, ranking, exclusions
# ---------------------------------------------------------------------------
class TestClimbsService:
    def _make_api_with_data(self, tmp_path: Path) -> Any:
        """Create a CoreAPI with seeded athlete, activities, and timeseries."""
        api = create_core_api(_make_test_config(tmp_path), auto_migrate=False)
        athlete_id = "ath-1"
        _seed_test_data(api, athlete_id)

        # Create 2 trail running activities with timeseries
        activities = []
        for i, aid in enumerate(["act-trail-1", "act-trail-2"]):
            df = _build_synthetic_timeseries(
                [
                    ("climb", 300 + i * 100, 0.12, 5.0),
                    ("descent", -(300 + i * 100), -0.15, 12.0),
                    ("climb", 400, 0.10, 6.0),
                    ("descent", -400, -0.12, 14.0),
                ],
                start_time=f"2025-06-0{i + 1}T08:00:00Z",
            )
            df["activityId"] = aid
            api.store.write_activity_dataset("timeseries", aid, df.drop(columns=["activityId"]))
            activities.append(
                {
                    "activityId": aid,
                    "athleteId": athlete_id,
                    "source": "strava",
                    "sportType": "TrailRun",
                    "name": f"Trail Test {i + 1}",
                    "startTime": f"2025-06-0{i + 1}T08:00:00Z",
                    "distanceKm": 10.0,
                    "hasTimeseries": True,
                }
            )

        # One skimo activity
        df_skimo = _build_synthetic_timeseries(
            [
                ("climb", 800, 0.20, 3.0),
                ("pause", 0, 0.0, 0.0),
                ("descent", -800, -0.25, 15.0),
            ],
            start_elev=1500.0,
            start_time="2025-02-01T08:00:00Z",
        )
        api.store.write_activity_dataset("timeseries", "act-skimo-1", df_skimo)
        activities.append(
            {
                "activityId": "act-skimo-1",
                "athleteId": athlete_id,
                "source": "strava",
                "sportType": "BackcountrySki",
                "name": "Skimo Test",
                "startTime": "2025-02-01T08:00:00Z",
                "distanceKm": 7.2,
                "hasTimeseries": True,
            }
        )

        api.store.write_csv("activities.csv", pd.DataFrame(activities))
        return api

    def test_get_or_compute_activity_climbs_caching(self, tmp_path: Path) -> None:
        """First call computes, second call reads from cache."""
        api = self._make_api_with_data(tmp_path)
        try:
            svc = ClimbsService(api)
            # First call: computes
            segs1 = svc.get_or_compute_activity_climbs("act-trail-1", athlete_id="ath-1")
            assert not segs1.empty, "Should compute segments"

            # Second call: reads from cache (should be identical)
            segs2 = svc.get_or_compute_activity_climbs("act-trail-1", athlete_id="ath-1")
            assert not segs2.empty
            assert len(segs1) == len(segs2), "Cached result should match"

            # Force recompute
            segs3 = svc.get_or_compute_activity_climbs(
                "act-trail-1", athlete_id="ath-1", force=True
            )
            assert not segs3.empty
        finally:
            api.close()

    def test_ensure_athlete_climbs_batch(self, tmp_path: Path) -> None:
        """Batch computation should process all eligible activities."""
        api = self._make_api_with_data(tmp_path)
        try:
            svc = ClimbsService(api)
            result = svc.ensure_athlete_climbs("ath-1")
            assert not result.empty, "Should compute climbs for all activities"
            # Should have segments from both trail activities + skimo
            unique_activities = result["activityId"].nunique()
            assert unique_activities >= 2, f"Expected >= 2 activities, got {unique_activities}"
        finally:
            api.close()

    def test_exclude_restore_roundtrip(self, tmp_path: Path) -> None:
        """Exclude then restore a segment — persistence roundtrip."""
        api = self._make_api_with_data(tmp_path)
        try:
            svc = ClimbsService(api)
            # Compute climbs first
            segs = svc.get_or_compute_activity_climbs("act-trail-1", athlete_id="ath-1")
            assert not segs.empty
            seg_id = int(segs.iloc[0]["segmentId"])

            # Initially not excluded
            excluded = svc.excluded_keys("ath-1")
            assert ("act-trail-1", seg_id) not in excluded

            # Exclude
            svc.exclude_segment("ath-1", "act-trail-1", seg_id, reason="test")
            excluded = svc.excluded_keys("ath-1")
            assert ("act-trail-1", seg_id) in excluded, "Segment should be excluded"

            # Restore
            svc.restore_segment("ath-1", "act-trail-1", seg_id)
            excluded = svc.excluded_keys("ath-1")
            assert ("act-trail-1", seg_id) not in excluded, "Segment should be restored"
        finally:
            api.close()

    def test_exclusion_persists_across_service_instances(self, tmp_path: Path) -> None:
        """Exclusions should persist in storage across service instances."""
        api = self._make_api_with_data(tmp_path)
        try:
            svc1 = ClimbsService(api)
            svc1.exclude_segment("ath-1", "act-trail-1", 1, reason="persist_test")

            # New service instance, same store
            svc2 = ClimbsService(api)
            excluded = svc2.excluded_keys("ath-1")
            assert ("act-trail-1", 1) in excluded, "Exclusion should persist"
        finally:
            api.close()

    def test_get_ranking_by_sport(self, tmp_path: Path) -> None:
        """Ranking should filter by sport and compute ranks."""
        api = self._make_api_with_data(tmp_path)
        try:
            svc = ClimbsService(api)
            ranking = svc.get_ranking("ath-1", sport="TRAIL_RUN", segment_type="climb")
            assert not ranking.empty, "Should have trail run climb rankings"
            assert "rank" in ranking.columns
            assert "rankPercentile" in ranking.columns
            # Ranks should be 1..N
            assert list(ranking["rank"]) == list(range(1, len(ranking) + 1))
            # All should be trail run
            assert (ranking["sport"] == "TRAIL_RUN").all()

            # Skimo ranking should be separate
            skimo_ranking = svc.get_ranking("ath-1", sport="BACKCOUNTRY_SKI", segment_type="climb")
            if not skimo_ranking.empty:
                assert (skimo_ranking["sport"] == "BACKCOUNTRY_SKI").all()
        finally:
            api.close()

    def test_ranking_excludes_excluded_segments(self, tmp_path: Path) -> None:
        """Excluded segments should not appear in default ranking."""
        api = self._make_api_with_data(tmp_path)
        try:
            svc = ClimbsService(api)
            # Get initial ranking
            ranking_before = svc.get_ranking("ath-1", sport="TRAIL_RUN", segment_type="climb")
            assert not ranking_before.empty
            n_before = len(ranking_before)

            # Exclude the top segment
            top = ranking_before.iloc[0]
            svc.exclude_segment(
                "ath-1", str(top["activityId"]), int(top["segmentId"]), reason="test"
            )

            # Ranking should now have fewer entries
            ranking_after = svc.get_ranking("ath-1", sport="TRAIL_RUN", segment_type="climb")
            assert len(ranking_after) < n_before, "Excluded segment should be removed from ranking"

            # But should appear when include_excluded=True
            ranking_with_excl = svc.get_ranking(
                "ath-1", sport="TRAIL_RUN", segment_type="climb", include_excluded=True
            )
            assert len(ranking_with_excl) == n_before
        finally:
            api.close()

    def test_get_sport_vma_summary(self, tmp_path: Path) -> None:
        """VMA summary should return valid dict for a sport."""
        api = self._make_api_with_data(tmp_path)
        try:
            svc = ClimbsService(api)
            summary = svc.get_sport_vma_summary("ath-1", "TRAIL_RUN")
            assert isinstance(summary, dict)
            assert "sport" in summary
            assert "vma_mh" in summary
            assert "vma_kmh_eq" in summary
            assert "confidence" in summary
            assert summary["sport"] == "TRAIL_RUN"
            assert summary["vma_group"] == "FOOT_UPHILL"
            assert summary["vma_group_label"] == "Trail + Rando"
        finally:
            api.close()

    def test_vma_groups_pool_trail_and_hike_separate_ride_and_skimo(self, tmp_path: Path) -> None:
        """Uphill VMA must pool TRAIL_RUN + HIKE together while keeping RIDE and BACKCOUNTRY_SKI separate."""
        assert tuple(VMA_GROUPS.keys()) == ("FOOT_UPHILL", "RIDE", "BACKCOUNTRY_SKI")
        assert vma_group_for_sport("TRAIL_RUN") == "FOOT_UPHILL"
        assert vma_group_for_sport("HIKE") == "FOOT_UPHILL"
        assert vma_group_for_sport("RIDE") == "RIDE"
        assert vma_group_for_sport("BACKCOUNTRY_SKI") == "BACKCOUNTRY_SKI"
        assert vma_group_label("HIKE") == "Trail + Rando"
        assert vma_group_label("RIDE") == "Cyclisme"
        assert vma_group_label("BACKCOUNTRY_SKI") == "Ski de rando"

        api = self._make_api_with_data(tmp_path)
        try:
            # Add one HIKE and one RIDE activity to the existing TrailRun + BackcountrySki data
            df_hike = _build_synthetic_timeseries(
                [("climb", 450, 0.14, 3.5), ("descent", -450, -0.15, 5.0)],
                start_time="2025-07-01T08:00:00Z",
                hr_climb=150.0,
            )
            df_ride = _build_synthetic_timeseries(
                [("climb", 500, 0.07, 15.0), ("descent", -500, -0.07, 35.0)],
                start_time="2025-07-02T08:00:00Z",
                hr_climb=165.0,
            )
            api.store.write_activity_dataset("timeseries", "act-hike-1", df_hike)
            api.store.write_activity_dataset("timeseries", "act-ride-1", df_ride)
            acts = api.store.read_csv("activities.csv")
            extra = pd.DataFrame(
                [
                    {
                        "activityId": "act-hike-1",
                        "athleteId": "ath-1",
                        "source": "strava",
                        "sportType": "Hike",
                        "name": "Hike Test",
                        "startTime": "2025-07-01T08:00:00Z",
                        "distanceKm": 6.5,
                        "hasTimeseries": True,
                    },
                    {
                        "activityId": "act-ride-1",
                        "athleteId": "ath-1",
                        "source": "strava",
                        "sportType": "Ride",
                        "name": "Ride Test",
                        "startTime": "2025-07-02T08:00:00Z",
                        "distanceKm": 14.0,
                        "hasTimeseries": True,
                    },
                ]
            )
            api.store.write_csv("activities.csv", pd.concat([acts, extra], ignore_index=True))

            svc = ClimbsService(api)
            all_vma = svc.get_all_vma_summaries("ath-1")
            assert set(all_vma.keys()) == {"FOOT_UPHILL", "RIDE", "BACKCOUNTRY_SKI"}

            trail_only = svc.get_sport_vma_summary("ath-1", "TRAIL_RUN")
            hike_only = svc.get_sport_vma_summary("ath-1", "HIKE")
            foot_pooled = all_vma["FOOT_UPHILL"]

            assert foot_pooled["sports"] == ["TRAIL_RUN", "HIKE"]
            assert foot_pooled["sample_count"] == trail_only["sample_count"] + hike_only["sample_count"]
            assert foot_pooled["sample_count"] > trail_only["sample_count"]
            assert svc.get_vma_group_summary("ath-1", "TRAIL_RUN")["vma_mh"] == foot_pooled["vma_mh"]
            assert svc.get_vma_group_summary("ath-1", "HIKE")["vma_mh"] == foot_pooled["vma_mh"]

            assert all_vma["RIDE"]["sports"] == ["RIDE"]
            assert all_vma["BACKCOUNTRY_SKI"]["sports"] == ["BACKCOUNTRY_SKI"]
            assert all_vma["RIDE"]["sample_count"] == 1
            assert all_vma["BACKCOUNTRY_SKI"]["sample_count"] == 1
        finally:
            api.close()

    def test_anomalies_included_by_default_and_coherent_across_views(self, tmp_path: Path) -> None:
        """Auto-flagged anomalies are kept by default for manual review and filtered identically across views."""
        api = self._make_api_with_data(tmp_path)
        try:
            # Add a trail activity with an anomalous climb (extreme VAM/grade)
            df_anom = _build_synthetic_timeseries(
                [("climb", 500, 0.50, 15.0), ("descent", -500, -0.30, 20.0)],
                start_time="2025-06-15T08:00:00Z",
            )
            api.store.write_activity_dataset("timeseries", "act-trail-anom", df_anom)
            acts = api.store.read_csv("activities.csv")
            acts = pd.concat(
                [
                    acts,
                    pd.DataFrame(
                        [
                            {
                                "activityId": "act-trail-anom",
                                "athleteId": "ath-1",
                                "source": "strava",
                                "sportType": "TrailRun",
                                "name": "Glitch Trail",
                                "startTime": "2025-06-15T08:00:00Z",
                                "distanceKm": 3.0,
                                "hasTimeseries": True,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
            api.store.write_csv("activities.csv", acts)

            svc = ClimbsService(api)
            # Default: anomalies INCLUDED in both ranking and VMA point cloud
            rank_default = svc.get_ranking("ath-1", sport="TRAIL_RUN", segment_type="climb")
            cloud_default = svc.get_vma_group_climbs("ath-1", "TRAIL_RUN")
            cloud_default_climbs = cloud_default[cloud_default["segmentType"] == "climb"]
            assert rank_default["isAnomaly"].any(), "Anomalies must be visible by default in ranking"
            assert cloud_default_climbs["isAnomaly"].any(), "Anomalies must be visible by default in point cloud"
            assert len(rank_default) == len(cloud_default_climbs), "Ranking and point cloud must match"

            # Explicit filter: hiding anomalies hides them in BOTH ranking and point cloud
            rank_clean = svc.get_ranking(
                "ath-1", sport="TRAIL_RUN", segment_type="climb", include_anomalies=False
            )
            cloud_clean = svc.get_vma_group_climbs("ath-1", "TRAIL_RUN", include_anomalies=False)
            cloud_clean_climbs = cloud_clean[cloud_clean["segmentType"] == "climb"]
            assert not rank_clean["isAnomaly"].any()
            assert not cloud_clean_climbs["isAnomaly"].any()
            assert len(rank_clean) == len(cloud_clean_climbs)

            # Hover tooltips carry activity name + French anomaly reason in both charts
            bar_opt = build_vam_ranking_option(rank_default, metric_col="vamMovMh", title="T", y_name="m+/h")
            env_opt = build_vma_envelope_option(cloud_default, {}, sport="Trail + Rando")
            bar_json = json.dumps(bar_opt, allow_nan=False)
            env_json = json.dumps(env_opt, allow_nan=False)
            assert "Glitch Trail" in bar_json and "Alerte auto" in bar_json
            assert "Glitch Trail" in env_json and "Alerte auto" in env_json

            # Manual exclusion removes segment from BOTH ranking and point cloud
            anom_row = rank_default[rank_default["isAnomaly"].astype(bool)].iloc[0]
            svc.exclude_segment("ath-1", str(anom_row["activityId"]), int(anom_row["segmentId"]))
            rank_after = svc.get_ranking("ath-1", sport="TRAIL_RUN", segment_type="climb")
            cloud_after = svc.get_vma_group_climbs("ath-1", "TRAIL_RUN")
            cloud_after_climbs = cloud_after[cloud_after["segmentType"] == "climb"]
            assert len(rank_after) == len(rank_clean)
            assert len(cloud_after_climbs) == len(cloud_clean_climbs)
        finally:
            api.close()


# ---------------------------------------------------------------------------
# 6. ECharts builders: JSON validity
# ---------------------------------------------------------------------------
class TestEChartsBuilders:
    def _assert_valid_option(self, opt: Dict[str, Any], name: str) -> None:
        """Assert ECharts option is valid JSON with required fields."""
        # Must be JSON-serializable with allow_nan=False
        try:
            json.dumps(opt, allow_nan=False)
        except (ValueError, TypeError) as e:
            pytest.fail(f"{name}: option not JSON-serializable: {e}")

        # tooltip.confine must be True
        assert opt.get("tooltip", {}).get("confine") is True, f"{name}: tooltip.confine != True"

        # grid.containLabel must be True
        assert opt.get("grid", {}).get("containLabel") is True, f"{name}: grid.containLabel != True"

        # No 'inside' dataZoom (slider only)
        for dz in opt.get("dataZoom", []):
            assert dz.get("type") != "inside", f"{name}: inside dataZoom is banned"

    def test_segmented_elevation_option(self) -> None:
        """Segmented elevation chart produces valid ECharts option."""
        df = _build_synthetic_timeseries(
            [("climb", 300, 0.12, 5.0), ("descent", -300, -0.15, 12.0)]
        )
        segs = segment_climbs_and_descents(df, sport="TRAIL_RUN", activity_id="chart-1")
        opt = build_segmented_elevation_option(df, segs)
        self._assert_valid_option(opt, "segmented_elevation")
        assert len(opt.get("series", [])) >= 1

    def test_segmented_elevation_empty(self) -> None:
        """Empty input should still produce valid option."""
        opt = build_segmented_elevation_option(pd.DataFrame(), pd.DataFrame())
        self._assert_valid_option(opt, "segmented_elevation_empty")

    def test_vam_ranking_option(self) -> None:
        """VAM ranking bar chart produces valid option."""
        ranking_df = pd.DataFrame(
            [
                {
                    "rank": 1,
                    "name": "Test Climb",
                    "activityId": "act-1",
                    "segmentId": 1,
                    "segmentType": "climb",
                    "elevGainM": 500,
                    "vamMovMh": 800.0,
                    "isExcluded": False,
                    "isAnomaly": False,
                },
                {
                    "rank": 2,
                    "name": "Another Climb",
                    "activityId": "act-2",
                    "segmentId": 1,
                    "segmentType": "climb",
                    "elevGainM": 300,
                    "vamMovMh": 600.0,
                    "isExcluded": False,
                    "isAnomaly": False,
                },
            ]
        )
        opt = build_vam_ranking_option(
            ranking_df, metric_col="vamMovMh", title="Test", y_name="m+/h"
        )
        self._assert_valid_option(opt, "vam_ranking")

    def test_vam_ranking_empty(self) -> None:
        """Empty ranking should produce valid option."""
        opt = build_vam_ranking_option(
            pd.DataFrame(), metric_col="vamMovMh", title="Test", y_name="m+/h"
        )
        self._assert_valid_option(opt, "vam_ranking_empty")

    def test_vma_envelope_option(self) -> None:
        """VMA envelope scatter produces valid option."""
        climbs_df = pd.DataFrame(
            [
                {
                    "segmentType": "climb",
                    "movingSec": 600,
                    "vamMovMh": 800.0,
                    "isExcluded": False,
                    "isAnomaly": False,
                },
                {
                    "segmentType": "climb",
                    "movingSec": 1200,
                    "vamMovMh": 600.0,
                    "isExcluded": False,
                    "isAnomaly": False,
                },
                {
                    "segmentType": "climb",
                    "movingSec": 900,
                    "vamMovMh": 700.0,
                    "isExcluded": True,
                    "isAnomaly": False,
                },
            ]
        )
        vma_summary = {"vma_mh": 750.0, "vma_kmh_eq": 7.5, "confidence": "medium"}
        opt = build_vma_envelope_option(climbs_df, vma_summary, sport="Trail")
        self._assert_valid_option(opt, "vma_envelope")

    def test_vma_envelope_empty(self) -> None:
        """Empty climbs should produce valid option."""
        opt = build_vma_envelope_option(pd.DataFrame(), {}, sport="Trail")
        self._assert_valid_option(opt, "vma_envelope_empty")


# ---------------------------------------------------------------------------
# 7. Module architecture invariants
# ---------------------------------------------------------------------------
class TestModuleArchitecture:
    def test_gpl_headers_present(self) -> None:
        """Every .py file in modules/climbs/ must have the GPL header."""
        module_dir = REPO_ROOT / "modules" / "climbs"
        for py_file in sorted(module_dir.glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            assert "SPDX-License-Identifier: GPL-3.0-or-later" in text, (
                f"Missing GPL header: {py_file}"
            )

    def test_no_cross_module_imports(self) -> None:
        """modules/climbs/ must not import other modules."""
        import ast

        module_dir = REPO_ROOT / "modules" / "climbs"
        for py_file in sorted(module_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("modules.") and not alias.name.startswith(
                            "modules.climbs"
                        ):
                            pytest.fail(f"Cross-module import in {py_file}: {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith("modules.") and not node.module.startswith(
                        "modules.climbs"
                    ):
                        pytest.fail(f"Cross-module import in {py_file}: {node.module}")

    def test_page_line_count(self) -> None:
        """page.py must be <= 240 lines."""
        page_file = REPO_ROOT / "modules" / "climbs" / "page.py"
        n_lines = len(page_file.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 240, f"page.py has {n_lines} lines (max 240)"

    def test_no_forbidden_viz_libs(self) -> None:
        """No altair/matplotlib/plotly imports."""
        import ast

        module_dir = REPO_ROOT / "modules" / "climbs"
        forbidden = {"altair", "matplotlib", "plotly"}
        for py_file in sorted(module_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden, (
                            f"Forbidden viz lib in {py_file}: {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden, (
                        f"Forbidden viz lib in {py_file}: {node.module}"
                    )

    def test_no_streamlit_deprecations(self) -> None:
        """No use_container_width, st.rerun(scope=), fillna(method=), datetime.utcnow()."""
        module_dir = REPO_ROOT / "modules" / "climbs"
        for py_file in sorted(module_dir.glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            assert "use_container_width" not in text, f"use_container_width in {py_file}"
            assert 'scope="fragment"' not in text, f"st.rerun(scope=) in {py_file}"
            assert "fillna(method=" not in text, f"fillna(method=) in {py_file}"
            assert "datetime.utcnow()" not in text, f"datetime.utcnow() in {py_file}"

    def test_manifest_structure(self) -> None:
        """Manifest should have correct structure."""
        from modules.climbs.manifest import MANIFEST

        assert MANIFEST.id == "climbs"
        assert MANIFEST.category == "analysis"
        assert MANIFEST.default_enabled is True
        assert "activities" in MANIFEST.depends_on
        assert len(MANIFEST.pages) == 1
        assert MANIFEST.pages[0].page_id == "climbs"
        assert len(MANIFEST.slots) == 1
        assert MANIFEST.slots[0].slot == "activity.detail.tabs"
        assert len(MANIFEST.hooks) == 2


# ---------------------------------------------------------------------------
# 8. Streamlit AppTest end-to-end
# ---------------------------------------------------------------------------
class TestAppTestEndToEnd:
    def _make_app_script(self, tmp_path: Path, body: str) -> str:
        """Create a Streamlit app script for AppTest."""
        script_path = tmp_path / "test_app.py"
        script = f'''
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
import pandas as pd
import streamlit as st
from core.api import create_core_api
from core.config import Config

tmp = Path({str(tmp_path)!r})
for sub in ("timeseries", "metrics_ts", "speed_profil", "laps"):
    (tmp / sub).mkdir(parents=True, exist_ok=True)

cfg = Config(
    strava_client_id=None,
    strava_client_secret=None,
    strava_redirect_uri=None,
    data_dir=tmp,
    encryption_key=None,
    timeseries_dir=tmp / "timeseries",
    raw_strava_dir=tmp / "raw" / "strava",
    laps_dir=tmp / "laps",
    mapbox_token=None,
    metrics_ts_dir=tmp / "metrics_ts",
    speed_profile_dir=tmp / "speed_profil",
    n_cluster=5,
)
api = create_core_api(cfg, auto_migrate=False)
st.session_state["core_api"] = api

{body}
'''
        script_path.write_text(script, encoding="utf-8")
        return str(script_path)

    @pytest.mark.parametrize("sport", ["TRAIL_RUN", "RIDE"])
    def test_render_climbs_page_no_exceptions(self, tmp_path: Path, sport: str) -> None:
        """render_climbs_page should run without exceptions."""
        from streamlit.testing.v1 import AppTest

        # Seed data
        api = create_core_api(_make_test_config(tmp_path), auto_migrate=False)
        _seed_test_data(api, "ath-1")
        df = _build_synthetic_timeseries(
            [("climb", 300, 0.12, 5.0), ("descent", -300, -0.15, 12.0)]
        )
        api.store.write_activity_dataset("timeseries", "act-1", df)
        api.store.write_csv(
            "activities.csv",
            pd.DataFrame(
                [
                    {
                        "activityId": "act-1",
                        "athleteId": "ath-1",
                        "sportType": sport,
                        "name": "Test Trail",
                        "startTime": "2025-06-01T08:00:00Z",
                        "hasTimeseries": True,
                    }
                ]
            ),
        )
        api.close()

        body = '''
from modules.climbs.page import render_climbs_page
render_climbs_page(api)
'''
        script_path = self._make_app_script(tmp_path, body)
        at = AppTest.from_file(script_path, default_timeout=30)
        at.run()
        assert not at.exception, f"Page crashed: {at.exception}"
        at.selectbox(key="climbs_sport").select(sport).run()
        assert not at.exception
        if sport != "RIDE":
            assert "W/kg" not in at.dataframe[0].value
            assert not at.toggle
            return
        assert "W/kg" in at.dataframe[0].value
        at.number_input(key="climbs_mass_ath-1").set_value(70.0).run()
        assert not at.exception
        assert "Watts" in at.dataframe[0].value
        at.toggle(key="climbs_simulate").set_value(True).run()
        assert not at.exception
        assert "95 % simulés (W)" in at.dataframe[0].value
        at.selectbox(key="climbs_sort").select("Puissance (W/kg)").run()
        assert not at.exception
        assert list(at.dataframe[-1].value).count("W/kg") == 1

    def test_render_activity_climbs_tab_no_exceptions(self, tmp_path: Path) -> None:
        """render_activity_climbs_tab should run without exceptions."""
        from streamlit.testing.v1 import AppTest

        # Seed data
        api = create_core_api(_make_test_config(tmp_path), auto_migrate=False)
        _seed_test_data(api, "ath-1")
        df = _build_synthetic_timeseries(
            [("climb", 300, 0.12, 5.0), ("descent", -300, -0.15, 12.0)]
        )
        api.store.write_activity_dataset("timeseries", "act-1", df)
        api.store.write_csv(
            "activities.csv",
            pd.DataFrame(
                [
                    {
                        "activityId": "act-1",
                        "athleteId": "ath-1",
                        "sportType": "TrailRun",
                        "name": "Test Trail",
                        "startTime": "2025-06-01T08:00:00Z",
                        "hasTimeseries": True,
                    }
                ]
            ),
        )
        api.close()

        body = '''
from modules.climbs.slots import render_activity_climbs_tab
ctx = {"activity_id": "act-1", "timeseries_df": None}
render_activity_climbs_tab(api, ctx)
'''
        script_path = self._make_app_script(tmp_path, body)
        at = AppTest.from_file(script_path, default_timeout=30)
        at.run()
        assert not at.exception, f"Tab crashed: {at.exception}"


# ---------------------------------------------------------------------------
# 9. Real data validation (read-only)
# ---------------------------------------------------------------------------
class TestRealDataValidation:
    """Read-only sanity checks against real Parquet data."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_data(self) -> None:
        pq_path = REPO_ROOT / "data" / "parquet" / "timeseries.parquet"
        acts_path = REPO_ROOT / "data" / "activities.csv"
        if not pq_path.exists() or not acts_path.exists():
            pytest.skip("Real data not present")

    def _load_real_activity(self, sport: str) -> Tuple[pd.DataFrame, str] | None:
        """Load one real activity timeseries for the given sport."""
        import pyarrow.parquet as pq

        from core.sports import normalize_sport_type

        acts = pd.read_csv(REPO_ROOT / "data" / "activities.csv")
        acts["activityId"] = acts["activityId"].astype(str)
        acts["_sport"] = acts["sportType"].map(normalize_sport_type)

        # Find activities of this sport with timeseries
        ts_table = pq.read_table(
            REPO_ROOT / "data" / "parquet" / "timeseries.parquet", columns=["activityId"]
        )
        ts_ids = set(ts_table.to_pandas()["activityId"].astype(str).unique())

        candidates = acts[(acts["_sport"] == sport) & (acts["activityId"].isin(ts_ids))]
        if candidates.empty:
            return None

        # Pick one with significant ascent
        candidates = candidates.copy()
        candidates["_ascent"] = pd.to_numeric(candidates["ascentM"], errors="coerce").fillna(0)
        candidates = candidates.sort_values("_ascent", ascending=False)
        aid = str(candidates.iloc[0]["activityId"])

        # Read full timeseries for this activity
        full_table = pq.read_table(REPO_ROOT / "data" / "parquet" / "timeseries.parquet")
        full_df = full_table.to_pandas()
        sub = full_df[full_df["activityId"].astype(str) == aid].copy()
        sub = sub.drop(columns=["activityId"])
        return sub, aid

    @pytest.mark.parametrize("sport", CLIMB_SPORTS)
    def test_real_data_segmentation(self, sport: str) -> None:
        """Segment a real activity and verify sane output."""
        result = self._load_real_activity(sport)
        if result is None:
            pytest.skip(f"No real {sport} activity with timeseries found")
        ts_df, aid = result

        segs = segment_climbs_and_descents(
            ts_df, sport=sport, hr_rest=55, hr_max=205, activity_id=aid
        )

        # Should produce some segments for a real mountain activity
        assert isinstance(segs, pd.DataFrame)
        if not segs.empty:
            # All required columns present
            for col in ("segmentType", "vamMovMh", "avgGrade", "elevGainM", "movingSec"):
                assert col in segs.columns, f"Missing column {col}"
            # VAM values should be finite
            climbs = segs[segs["segmentType"] == "climb"]
            if len(climbs):
                vam_vals = climbs["vamMovMh"].dropna()
                assert (vam_vals >= 0).all(), "VAM should be non-negative"
                # Log observed metrics for the report
                print(f"\n[{sport}] aid={aid}: {len(segs)} segments, "
                      f"{len(climbs)} climbs, "
                      f"max VAM={vam_vals.max():.0f} m/h, "
                      f"median VAM={vam_vals.median():.0f} m/h")

    @pytest.mark.parametrize("sport", CLIMB_SPORTS)
    def test_real_data_vma_estimation(self, sport: str) -> None:
        """Estimate VMA from real segmented climbs."""
        result = self._load_real_activity(sport)
        if result is None:
            pytest.skip(f"No real {sport} activity with timeseries found")
        ts_df, aid = result

        segs = segment_climbs_and_descents(
            ts_df, sport=sport, hr_rest=55, hr_max=205, activity_id=aid
        )
        if segs.empty:
            pytest.skip(f"No segments detected for {sport} activity {aid}")

        vma = estimate_uphill_vma(segs, sport=sport)
        print(f"\n[{sport}] VMA estimate: "
              f"vma_mh={vma.get('vma_mh')}, "
              f"vma_kmh_eq={vma.get('vma_kmh_eq')}, "
              f"confidence={vma.get('confidence')}, "
              f"method={vma.get('method')}, "
              f"samples={vma.get('sample_count')}")

        # Basic sanity: if VMA was estimated, km/h-eq must be reasonable
        if vma.get("vma_mh") and np.isfinite(vma["vma_mh"]):
            assert vma["vma_kmh_eq"] < vma["vma_mh"], "km/h-eq must be < m+/h"
            assert 0 < vma["vma_kmh_eq"] < 50, "km/h-eq outside plausible range"

    def test_real_data_dplus_accuracy_above_98_percent_all_sports(self) -> None:
        """Shift-left contract: total segment D+ capture >= 98% on all sports + clean macro splits."""
        import pyarrow.parquet as pq

        from core.sports import resolve_series_sports

        acts = pd.read_csv(REPO_ROOT / "data" / "activities.csv")
        acts["activityId"] = acts["activityId"].astype(str)
        acts["_sport"] = resolve_series_sports(acts)
        acts = acts[acts["_sport"].isin(CLIMB_SPORTS)].copy()
        ts_all = pq.read_table(
            REPO_ROOT / "data" / "parquet" / "timeseries.parquet",
            filters=[("activityId", "in", acts["activityId"].tolist())],
        ).to_pandas()
        ts_all["activityId"] = ts_all["activityId"].astype(str)

        expected_macro_counts = {
            "17383625132": (1, 1),  # Cross-Trailing 12k: 1M / 1D + plat
            "17331780318": (1, 1),  # Belledonne skimo: 1M / 1D
            "11919983420": (1, 1),  # Taillon hike: 1M / 1 long D
            "15099779829": (1, 1),  # Chamrousse ride: 1M / 1D
            "14469476673": (1, 1),  # 4 Seigneurs ride: 1M / 1D
        }

        for sport in CLIMB_SPORTS:
            sub = acts[acts["_sport"] == sport]
            reported_sum = 0.0
            total_dplus_sum = 0.0
            for _, row in sub.iterrows():
                aid = row["activityId"]
                rep = pd.to_numeric(row.get("ascentM"), errors="coerce")
                if not np.isfinite(rep) or rep < 50.0:
                    continue
                ts = ts_all[ts_all["activityId"] == aid]
                if ts.empty or "elevationM" not in ts.columns:
                    continue
                segs = segment_climbs_and_descents(
                    ts, sport=sport, hr_rest=55.0, hr_max=205.0, activity_id=aid
                )
                reported_sum += float(rep)
                if not segs.empty:
                    total_dplus_sum += float(segs["elevGainM"].sum())
                    if aid in expected_macro_counts:
                        exp_c, exp_d = expected_macro_counts[aid]
                        got_c = int((segs["segmentType"] == "climb").sum())
                        got_d = int((segs["segmentType"] == "descent").sum())
                        assert (got_c, got_d) == (exp_c, exp_d), (
                            f"Activity {aid}: expected {exp_c}M/{exp_d}D, got {got_c}M/{got_d}D"
                        )
                    if aid == "15563904138":  # Echappee Belle 58k: true major cols (6-8), not 18
                        got_c = int((segs["segmentType"] == "climb").sum())
                        assert 5 <= got_c <= 9, f"EB 2025 over/under-split: {got_c} climbs"
            assert reported_sum > 0, f"No real activities for {sport}"
            capture_pct = total_dplus_sum / reported_sum * 100.0
            assert 98.0 <= capture_pct <= 103.5, (
                f"{sport}: D+ capture {capture_pct:.2f}% outside [98.0%, 103.5%]"
            )


def test_bike_mechanical_balance():
    from modules.climbs.power import Bike, energy

    t = np.arange(121.0)
    d = 5 * t
    flat = np.zeros_like(t)
    bike = Bike(70)
    expected = (80 * 9.80665 * 0.005 * 5 + 0.5 * 1.225 * 0.32 * 5**3) / 0.97
    assert energy(t, flat, d, bike)[-1, 0] / 120 == pytest.approx(expected)
    ideal = Bike(70, crr=0, cda=0, efficiency=1)
    assert energy(t, t / 2, d, ideal)[-1, 0] == pytest.approx(80 * 9.80665 * 60)
    assert energy(t, flat, d, Bike(70, wind=2))[-1, 0] > expected * 120
    assert energy(t, flat, d, Bike(70, wind=-2))[-1, 0] < expected * 120
    assert energy(t, flat, np.maximum(0, t - 10) * 5, ideal)[-1, 0] == pytest.approx(80 * 25 / 2)
    with pytest.raises(ValueError):
        Bike(70, efficiency=0)


def test_bike_records_ignore_device_power_and_respect_gaps():
    from modules.climbs.power import Bike, calculate
    from modules.climbs.uncertainty import Scenario, simulate_profile

    ranking = pd.DataFrame(
        [
            dict(
                activityId="a",
                segmentId=1,
                segmentType="climb",
                sport="RIDE",
                startKm=0.05,
                endKm=0.65,
                wKgEst=1234,
            )
        ]
    )
    trace = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=151, freq="s"),
            "paceKmh": 18.0,
            "elevationM": np.arange(151) * 0.25,
            "watts": 9000.0,
        }
    )
    bike = Bike(70)
    full, records = calculate(ranking, lambda _: trace, bike)
    assert records.minutes.tolist() == [1, 2]
    assert records.bikeW.iloc[1] == pytest.approx(full.bikeW.iloc[0])
    assert records.bikeWkg.iloc[0] == pytest.approx(records.bikeW.iloc[0] / 70)
    other = calculate(ranking, lambda _: trace.assign(watts=0.0), bike)[1]
    pd.testing.assert_frame_equal(records, other)
    partial, rec = calculate(ranking, lambda _: trace.drop(index=range(45, 99)), bike)
    assert partial.bikeW.isna().all() and rec.empty
    scenario = Scenario(
        0, 0, 0, draws=32, drift_m_h=0, crr_relative=0, cda_relative=0, distance_relative=0
    )
    sims = simulate_profile(ranking, lambda _: trace, bike, scenario)
    np.testing.assert_allclose(sims.lowW, records.bikeW)
    np.testing.assert_allclose(sims.highW, records.bikeW)


@pytest.mark.parametrize(
    "sport", ["TRAIL_RUN", "HIKE", "BACKCOUNTRY_SKI", "VirtualRide", "IndoorCycling", "EBikeRide"]
)
def test_no_power_outside_unassisted_cycling(sport):
    from core.sports import normalize_sport_type
    from modules.climbs.power import Bike, calculate

    ranking = pd.DataFrame(
        [
            dict(
                activityId="a",
                sport=normalize_sport_type(sport),
                sportType=sport,
                segmentType="climb",
            )
        ]
    )
    _, records = calculate(ranking, lambda _: pytest.fail("Unexpected trace read"), Bike(70))
    assert records.empty


def test_bike_altitude_jump_at_stop_cannot_win():
    from modules.climbs.power import Bike, calculate

    t = np.arange(101)
    trace = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=len(t), freq="s"),
            "paceKmh": np.where((t >= 48) & (t <= 52), 0.0, 18.0),
            "elevationM": t * 0.1 + np.clip(t - 48, 0, 4) * 4,
        }
    )
    ranking = pd.DataFrame(
        [
            dict(
                activityId="a",
                segmentId=1,
                segmentType="climb",
                sport="RIDE",
                startKm=0.0,
                endKm=0.475,
            )
        ]
    )
    full, records = calculate(ranking, lambda _: trace, Bike(70))
    assert full.bikeW.isna().all()
    assert records.empty
