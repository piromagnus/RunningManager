"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Contract tests for the pluggable `similar_activities` module: polyline decoding,
route fingerprint resampling & shape classification, direction-aware Chamfer /
corridor matching, strict same-sport comparability gates (Mode B profile +
optional ±HRR intensity), progression physiology (EF, Iso-FC, VAM, Pa:HR
decoupling), Theil-Sen trend CI guards, service latency, recurring-route
clustering, ECharts JSON safety, architectural invariants and AppTest renders.
"""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from core.api import create_core_api
from core.config import Config
from modules.similar_activities.charts import (
    build_decoupling_bar_option,
    build_progression_chart_option,
    build_speed_vs_hr_shift_option,
)
from modules.similar_activities.fingerprint import (
    FINGERPRINT_POINTS,
    build_route_fingerprint,
    classify_geo_match,
    classify_route_shape,
    cluster_route_fingerprints,
    compare_fingerprints,
    decode_google_polyline,
    decode_points_b64,
    encode_points_b64,
    haversine_m,
    resample_track,
)
from modules.similar_activities.progression import (
    PROFILE_GATES,
    compute_activity_aerobic_decoupling,
    compute_activity_progression_metrics,
    compute_longitudinal_trend,
    profile_gates_for,
    score_profile_similarity,
)
from modules.similar_activities.service import SimilarActivitiesService

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = REPO_ROOT / "modules" / "similar_activities"

CENTER_A = (45.10, 6.20)
CENTER_B = (46.60, 7.90)  # ~200 km away from CENTER_A


# ----------------------------------------------------------------------
# Synthetic GPS helpers
# ----------------------------------------------------------------------
def _loop_track(
    center: Tuple[float, float],
    radius_m: float = 800.0,
    n: int = 240,
    *,
    reverse: bool = False,
    noise_m: float = 0.0,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-loop GPS track (circle) around ``center`` with optional noise."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, n)
    lat0, lon0 = center
    dlat = radius_m * np.sin(angles) / 111_320.0
    dlon = radius_m * np.cos(angles) / (111_320.0 * math.cos(math.radians(lat0)))
    lat = lat0 + dlat
    lon = lon0 + dlon
    if noise_m > 0:
        lat = lat + rng.normal(0.0, noise_m / 111_320.0, n)
        lon = lon + rng.normal(0.0, noise_m / 111_320.0, n)
    if reverse:
        lat = lat[::-1].copy()
        lon = lon[::-1].copy()
    return lat, lon


def _line_track(
    start: Tuple[float, float],
    end: Tuple[float, float],
    n: int = 240,
) -> Tuple[np.ndarray, np.ndarray]:
    lat = np.linspace(start[0], end[0], n)
    lon = np.linspace(start[1], end[1], n)
    return lat, lon


def _out_and_back_track(
    center: Tuple[float, float], length_m: float = 3000.0, n: int = 240
) -> Tuple[np.ndarray, np.ndarray]:
    """Out-and-back track: straight out then straight back on the same path."""
    half = n // 2
    lat0, lon0 = center
    dlat_total = length_m / 111_320.0
    out_lat = np.linspace(lat0, lat0 + dlat_total, half)
    out_lon = np.full(half, lon0)
    back_lat = out_lat[::-1].copy()
    back_lon = out_lon[::-1].copy()
    return np.concatenate([out_lat, back_lat]), np.concatenate([out_lon, back_lon])


def _ts_df(lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"lat": lat, "lon": lon})


def _make_config(tmp_path: Path) -> Config:
    for sub in ("timeseries", "metrics_ts", "speed_profil"):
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


# ----------------------------------------------------------------------
# Fingerprint: polyline, resampling, shapes, encoding
# ----------------------------------------------------------------------
def test_polyline_decoder_known_sample() -> None:
    """Google's reference polyline decodes to the documented 3 coordinates."""
    pts = decode_google_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@")
    assert pts.shape == (3, 2)
    assert pts[0] == pytest.approx([38.5, -120.2], abs=1e-6)
    assert pts[1] == pytest.approx([40.7, -120.95], abs=1e-6)
    assert pts[2] == pytest.approx([43.252, -126.453], abs=1e-6)
    assert decode_google_polyline("").shape == (0, 2)


def test_resample_track_equidistant_points() -> None:
    """Resampling yields exactly 40 float32 points, equidistant, correct length."""
    lat, lon = _line_track((45.0, 6.0), (45.01, 6.0), n=500)
    pts, total_m = resample_track(lat, lon)
    assert pts.shape == (FINGERPRINT_POINTS, 2)
    assert pts.dtype == np.float32
    # 0.01 deg latitude ~ 1111.95 m
    assert total_m == pytest.approx(1111.95, rel=0.01)
    steps = haversine_m(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1])
    assert float(steps.std()) < 1.0  # equidistant within 1 m
    assert float(steps.mean()) == pytest.approx(total_m / (FINGERPRINT_POINTS - 1), rel=0.01)


def test_resample_drops_nan_and_consecutive_duplicates() -> None:
    lat = np.array([45.0, 45.0, np.nan, 45.001, 45.001, 45.002])
    lon = np.array([6.0, 6.0, 6.0, 6.0, 6.0, 6.0])
    pts, total_m = resample_track(lat, lon, n_points=10)
    assert pts.shape == (10, 2)
    assert total_m == pytest.approx(222.4, rel=0.02)
    empty_pts, empty_len = resample_track(np.array([np.nan]), np.array([np.nan]))
    assert empty_pts.shape == (0, 2)
    assert empty_len == 0.0


def test_classify_route_shape_loop_out_and_back_point_to_point() -> None:
    loop_lat, loop_lon = _loop_track(CENTER_A, radius_m=800.0)
    loop_pts, _ = resample_track(loop_lat, loop_lon)
    assert classify_route_shape(loop_pts) == "loop"

    oab_lat, oab_lon = _out_and_back_track(CENTER_A, length_m=3000.0)
    oab_pts, _ = resample_track(oab_lat, oab_lon)
    assert classify_route_shape(oab_pts) == "out_and_back"

    p2p_lat, p2p_lon = _line_track((45.0, 6.0), (45.05, 6.05))
    p2p_pts, _ = resample_track(p2p_lat, p2p_lon)
    assert classify_route_shape(p2p_pts) == "point_to_point"


def test_points_b64_roundtrip_varchar_safe() -> None:
    lat, lon = _loop_track(CENTER_A)
    pts, _ = resample_track(lat, lon)
    encoded = encode_points_b64(pts)
    assert isinstance(encoded, str)
    assert encoded.isascii()  # 100% Parquet/DuckDB/CSV VARCHAR safe
    decoded = decode_points_b64(encoded)
    assert decoded.shape == (FINGERPRINT_POINTS, 2)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, pts, rtol=1e-6, atol=1e-6)


def test_build_route_fingerprint_from_ts_and_polyline() -> None:
    lat, lon = _loop_track(CENTER_A)
    fp = build_route_fingerprint("a1", "TrailRun", ts_df=_ts_df(lat, lon))
    assert fp is not None
    assert fp["activityId"] == "a1"
    assert fp["sport"] == "TRAIL_RUN"  # canonical normalized
    assert fp["routeShape"] == "loop"
    assert fp["lengthM"] > 1000.0
    for key in (
        "ptsB64",
        "minLat",
        "minLon",
        "maxLat",
        "maxLon",
        "centroidLat",
        "centroidLon",
        "startLat",
        "startLon",
        "endLat",
        "endLon",
    ):
        assert key in fp
    assert fp["minLat"] <= fp["centroidLat"] <= fp["maxLat"]

    # Polyline fallback path (encode the same track with Google's algorithm).
    encoded_polyline = _encode_polyline(lat, lon)
    fp2 = build_route_fingerprint("a2", "Run", polyline=encoded_polyline)
    assert fp2 is not None
    assert fp2["sport"] == "RUN"

    # Too-short track -> None
    short = build_route_fingerprint("a3", "Run", ts_df=_ts_df(np.array([45.0, 45.00001]), np.array([6.0, 6.0])))
    assert short is None
    assert build_route_fingerprint("a4", "Run") is None


def _encode_polyline(lat: np.ndarray, lon: np.ndarray) -> str:
    """Google polyline encoder (precision 5) used only to test the decoder fallback."""
    output = []
    prev_lat = 0
    prev_lon = 0
    for la, lo in zip(lat, lon):
        ilat = int(round(float(la) * 1e5))
        ilon = int(round(float(lo) * 1e5))
        for delta in (ilat - prev_lat, ilon - prev_lon):
            delta = ~(delta << 1) if delta < 0 else (delta << 1)
            while delta >= 0x20:
                output.append(chr((0x20 | (delta & 0x1F)) + 63))
                delta >>= 5
            output.append(chr(delta + 63))
        prev_lat, prev_lon = ilat, ilon
    return "".join(output)


# ----------------------------------------------------------------------
# Fingerprint: comparison & classification
# ----------------------------------------------------------------------
def test_compare_fingerprints_same_reversed_and_offset() -> None:
    lat_a, lon_a = _loop_track(CENTER_A, noise_m=0.0, seed=1)
    pts_a, _ = resample_track(lat_a, lon_a)
    lat_b, lon_b = _loop_track(CENTER_A, noise_m=3.0, seed=2)
    pts_b, _ = resample_track(lat_b, lon_b)
    lat_r, lon_r = _loop_track(CENTER_A, reverse=True, noise_m=3.0, seed=3)
    pts_r, _ = resample_track(lat_r, lon_r)

    same = compare_fingerprints(pts_a, pts_b)
    assert same["direction"] == "same"
    assert same["chamfer_m"] < 15.0
    assert same["overlap_ratio"] >= 0.95

    rev = compare_fingerprints(pts_a, pts_r)
    assert rev["direction"] == "reversed"
    assert rev["chamfer_m"] < 15.0  # same roads, opposite direction still matches
    assert rev["overlap_ratio"] >= 0.95

    # Perpendicular offset ~60 m: same shape, shifted.
    offset_m = 60.0
    dlat = offset_m / 111_320.0
    pts_off = pts_a.copy()
    pts_off[:, 0] = pts_off[:, 0] + dlat
    off = compare_fingerprints(pts_a, pts_off)
    assert 30.0 < off["chamfer_m"] < 120.0
    assert off["overlap_ratio"] < 0.95

    # Completely different route (200 km away).
    lat_c, lon_c = _loop_track(CENTER_B)
    pts_c, _ = resample_track(lat_c, lon_c)
    far = compare_fingerprints(pts_a, pts_c)
    assert far["chamfer_m"] > 10_000.0
    assert far["overlap_ratio"] == 0.0


def test_compare_fingerprints_latency_budget() -> None:
    """40x40 vectorized comparison stays far under the interactive budget."""
    lat_a, lon_a = _loop_track(CENTER_A, seed=1)
    pts_a, _ = resample_track(lat_a, lon_a)
    lat_b, lon_b = _loop_track(CENTER_A, noise_m=5.0, seed=2)
    pts_b, _ = resample_track(lat_b, lon_b)
    compare_fingerprints(pts_a, pts_b)  # warm-up
    t0 = time.perf_counter()
    for _ in range(50):
        compare_fingerprints(pts_a, pts_b)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    assert elapsed_ms < 10.0, f"compare_fingerprints too slow: {elapsed_ms:.2f} ms"


def test_classify_geo_match_bands() -> None:
    label, score = classify_geo_match(10.0, 0.95, 0.95, 0.10)
    assert label == "Parcours identique"
    assert 85.0 <= score <= 100.0

    label, score = classify_geo_match(80.0, 0.70, 0.80, 0.50)
    assert label == "Parcours proche"
    assert 55.0 <= score <= 85.0

    label, score = classify_geo_match(120.0, 0.40, 0.50, 0.90)
    assert label == "Partiel"
    assert 35.0 <= score <= 55.0

    label, score = classify_geo_match(500.0, 0.10, 0.30, 0.90)
    assert label is None
    assert score == 0.0

    # Identical band requires ALL four conditions.
    assert classify_geo_match(10.0, 0.95, 0.95, 0.50)[0] != "Parcours identique"  # ascent too different
    assert classify_geo_match(10.0, 0.50, 0.95, 0.10)[0] != "Parcours identique"  # overlap too low


def test_cluster_route_fingerprints_union_find_and_sport_isolation() -> None:
    rows = []
    # 3 RUN on loop A (one reversed) -> one cluster
    for i, reverse in enumerate((False, True, False)):
        lat, lon = _loop_track(CENTER_A, reverse=reverse, noise_m=4.0, seed=10 + i)
        fp = build_route_fingerprint(f"run-{i}", "Run", ts_df=_ts_df(lat, lon))
        rows.append(fp)
    # 2 RIDE on the exact same GPS as loop A -> separate sport cluster
    for i in range(2):
        lat, lon = _loop_track(CENTER_A, noise_m=4.0, seed=20 + i)
        fp = build_route_fingerprint(f"ride-{i}", "Ride", ts_df=_ts_df(lat, lon))
        rows.append(fp)
    # 1 singleton RUN far away -> no cluster
    lat, lon = _loop_track(CENTER_B)
    rows.append(build_route_fingerprint("run-far", "Run", ts_df=_ts_df(lat, lon)))

    fp_df = pd.DataFrame([r for r in rows if r is not None])
    assignments = cluster_route_fingerprints(fp_df)

    run_cluster = {aid for aid, cid in assignments.items() if aid.startswith("run-") and aid != "run-far"}
    assert run_cluster == {"run-0", "run-1", "run-2"}
    assert len({assignments[a] for a in run_cluster}) == 1  # same cluster id
    assert assignments["run-0"].startswith("RUN_")

    ride_cluster = {aid for aid in assignments if aid.startswith("ride-")}
    assert ride_cluster == {"ride-0", "ride-1"}
    assert assignments["ride-0"].startswith("RIDE_")
    assert assignments["ride-0"] != assignments["run-0"]  # cross-sport never merged
    assert "run-far" not in assignments  # singletons excluded


# ----------------------------------------------------------------------
# Progression: profile gates & scoring
# ----------------------------------------------------------------------
def _target_row(**overrides: Any) -> pd.Series:
    base = {
        "activityId": "target",
        "sport": "RUN",
        "distanceKm": 10.0,
        "ascentM": 200.0,
        "movingSec": 3600.0,
        "avgHr": 150.0,
        "hrr": (150.0 - 55.0) / (195.0 - 55.0),
    }
    base.update(overrides)
    return pd.Series(base)


def _cand_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    base = {
        "sport": "RUN",
        "distanceKm": 10.0,
        "ascentM": 200.0,
        "movingSec": 3600.0,
        "avgHr": 150.0,
        "hrr": (150.0 - 55.0) / (195.0 - 55.0),
    }
    out = []
    for i, row in enumerate(rows):
        merged = dict(base)
        merged.update(row)
        merged.setdefault("activityId", f"c{i}")
        out.append(merged)
    return pd.DataFrame(out)


def test_profile_gates_per_sport() -> None:
    assert PROFILE_GATES["RUN"]["dist_tol"] == 0.15
    assert PROFILE_GATES["TRAIL_RUN"]["dist_tol"] == 0.20
    assert PROFILE_GATES["RIDE"]["ascent_tol"] == 0.30
    assert PROFILE_GATES["BACKCOUNTRY_SKI"]["steep_min_m_per_km"] is None
    assert PROFILE_GATES["HIKE"]["steep_min_m_per_km"] is None
    default = profile_gates_for("SWIM")
    assert default["dist_tol"] == 0.20
    assert profile_gates_for("run")["dist_tol"] == 0.15  # normalized


def test_score_profile_similarity_gates() -> None:
    target = _target_row()
    cands = _cand_df(
        [
            {"activityId": "good"},  # identical profile
            {"activityId": "too-long", "distanceKm": 16.0},  # +60% > 15% RUN gate
            {"activityId": "too-much-dplus", "ascentM": 600.0},  # +200% > 25%
            {"activityId": "too-steep", "distanceKm": 10.0, "ascentM": 200.0, "movingSec": 3600.0},
            {"activityId": "too-short-duration", "movingSec": 1800.0},  # -50% > 30%
            {"activityId": "too-small", "distanceKm": 0.2},  # hard validity gate
            {"activityId": "ride", "sport": "RIDE"},  # cross-sport hard gate
        ]
    )
    # Make "too-steep" actually steep: 900 m D+ over 10 km = 90 m/km vs target 20 m/km.
    cands.loc[cands["activityId"] == "too-steep", "ascentM"] = 900.0
    result = score_profile_similarity(target, cands, sport="RUN")
    by_id = result.set_index("activityId")

    assert bool(by_id.loc["good", "profileMatch"]) is True
    assert float(by_id.loc["good", "profileScore"]) > 90.0
    assert bool(by_id.loc["too-long", "profileMatch"]) is False
    assert bool(by_id.loc["too-much-dplus", "profileMatch"]) is False
    assert bool(by_id.loc["too-steep", "profileMatch"]) is False
    assert bool(by_id.loc["too-short-duration", "profileMatch"]) is False
    assert bool(by_id.loc["too-small", "profileMatch"]) is False
    assert bool(by_id.loc["ride", "profileMatch"]) is False


def test_cross_sport_never_matches_identical_profile() -> None:
    """RUN vs RIDE on identical numbers must never profile-match."""
    target = _target_row(sport="RUN")
    cands = _cand_df([{"activityId": "ride-1", "sport": "RIDE"}])
    result = score_profile_similarity(target, cands, sport="RUN")
    assert int(result["profileMatch"].sum()) == 0

    # And the reverse direction.
    target_ride = _target_row(sport="RIDE")
    cands_run = _cand_df([{"activityId": "run-1", "sport": "RUN"}])
    result2 = score_profile_similarity(target_ride, cands_run, sport="RIDE")
    assert int(result2["profileMatch"].sum()) == 0


def test_hrr_band_intensity_gate() -> None:
    """±5% HRR band filters easy vs race outings when enabled."""
    target = _target_row(avgHr=175.0, hrr=(175.0 - 55.0) / 140.0)  # hrr ~0.857 (race)
    easy = _cand_df([{"activityId": "easy", "avgHr": 140.0, "hrr": (140.0 - 55.0) / 140.0}])  # hrr ~0.607
    close = _cand_df([{"activityId": "close", "avgHr": 170.0, "hrr": (170.0 - 55.0) / 140.0}])  # hrr ~0.821

    off = score_profile_similarity(target, easy, sport="RUN", hrr_band=None)
    assert bool(off.set_index("activityId").loc["easy", "profileMatch"]) is True

    on = score_profile_similarity(target, easy, sport="RUN", hrr_band=0.05)
    assert bool(on.set_index("activityId").loc["easy", "profileMatch"]) is False

    on_close = score_profile_similarity(target, close, sport="RUN", hrr_band=0.05)
    assert bool(on_close.set_index("activityId").loc["close", "profileMatch"]) is True

    # hrr_band=True maps to the default 0.05 band.
    on_default = score_profile_similarity(target, easy, sport="RUN", hrr_band=True)
    assert bool(on_default.set_index("activityId").loc["easy", "profileMatch"]) is False


def test_score_profile_similarity_invalid_target() -> None:
    target = _target_row(distanceKm=0.1)  # below hard validity gate
    cands = _cand_df([{"activityId": "c0"}])
    result = score_profile_similarity(target, cands, sport="RUN")
    assert int(result["profileMatch"].sum()) == 0


# ----------------------------------------------------------------------
# Progression: aerobic decoupling (Pa:HR)
# ----------------------------------------------------------------------
def _synthetic_ts(
    duration_sec: int = 3600,
    pace_kmh: float = 10.0,
    hr_first: float = 150.0,
    hr_second: float = 150.0,
    elevation_fn: Any = None,
    hr_nan_share: float = 0.0,
    hr_switch_sec: Optional[float] = None,
    seed: int = 0,
) -> pd.DataFrame:
    n = duration_sec
    t = np.arange(n, dtype=float)
    timestamps = pd.to_datetime("2025-01-01T08:00:00Z") + pd.to_timedelta(t, unit="s")
    switch = n / 2 if hr_switch_sec is None else hr_switch_sec
    hr = np.where(t < switch, hr_first, hr_second).astype(float)
    if hr_nan_share > 0:
        rng = np.random.default_rng(seed)
        mask = rng.random(n) < hr_nan_share
        hr[mask] = np.nan
    elev = elevation_fn(t) if elevation_fn is not None else np.full(n, 500.0)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "hr": hr,
            "paceKmh": np.full(n, pace_kmh),
            "elevationM": elev,
        }
    )


def test_aerobic_decoupling_coupled_vs_drifted() -> None:
    coupled = _synthetic_ts(hr_first=150.0, hr_second=150.0)
    value = compute_activity_aerobic_decoupling(coupled)
    assert value is not None
    assert abs(value) < 5.0, f"coupled effort should decouple < 5%, got {value:.2f}%"

    # HR step aligned with the post-warm-up split midpoint (~1950 s): the first
    # half is [300 s, 1950 s) at 150 bpm, the second half at 175 bpm.
    drifted = _synthetic_ts(hr_first=150.0, hr_second=175.0, hr_switch_sec=1950.0)
    value = compute_activity_aerobic_decoupling(drifted)
    assert value is not None
    assert value > 10.0, f"drifted HR should decouple > 10%, got {value:.2f}%"
    # EF1/EF2 = (10/150)/(10/175) -> +16.7%
    assert value == pytest.approx((175.0 / 150.0 - 1.0) * 100.0, rel=0.05)


def test_aerobic_decoupling_with_elevation_uses_gap() -> None:
    """Hilly track with constant HR: GAP-corrected halves stay coupled."""
    ts = _synthetic_ts(
        hr_first=150.0,
        hr_second=150.0,
        elevation_fn=lambda t: 500.0 + 80.0 * np.sin(2.0 * np.pi * t / 1800.0),
    )
    value = compute_activity_aerobic_decoupling(ts)
    assert value is not None
    assert math.isfinite(value)
    assert abs(value) < 5.0


def test_aerobic_decoupling_validity_gates() -> None:
    short = _synthetic_ts(duration_sec=1800)  # < 45 min
    assert compute_activity_aerobic_decoupling(short) is None

    mostly_nan = _synthetic_ts(hr_nan_share=0.5, seed=42)  # < 80% valid
    assert compute_activity_aerobic_decoupling(mostly_nan) is None

    no_hr = _synthetic_ts().drop(columns=["hr"])
    assert compute_activity_aerobic_decoupling(no_hr) is None

    assert compute_activity_aerobic_decoupling(pd.DataFrame()) is None


# ----------------------------------------------------------------------
# Progression: metrics & longitudinal trends
# ----------------------------------------------------------------------
def test_compute_activity_progression_metrics() -> None:
    df = pd.DataFrame(
        [
            {
                "activityId": "a1",
                "distanceKm": 10.0,
                "movingSec": 3600.0,
                "ascentM": 200.0,
                "avgHr": 150.0,
                "distanceEqKm": 12.0,
            },
            {
                "activityId": "a2",
                "distanceKm": 20.0,
                "movingSec": 7200.0,
                "ascentM": 50.0,  # < 100 -> no VAM
                "avgHr": 140.0,
            },
        ]
    )
    out = compute_activity_progression_metrics(
        df,
        hr_rest=55.0,
        hr_max=195.0,
        sport_hr_slope=0.05,
        target_hr=150.0,
        distance_eq_factor=0.01,
    ).set_index("activityId")

    assert float(out.loc["a1", "speedKmh"]) == pytest.approx(10.0)
    assert float(out.loc["a1", "gapSpeedKmh"]) == pytest.approx(12.0)  # distanceEqKm / 1h
    assert float(out.loc["a1", "hrr"]) == pytest.approx((150.0 - 55.0) / 140.0)
    assert float(out.loc["a1", "efGap"]) == pytest.approx(12.0 / 150.0)
    assert float(out.loc["a1", "efHrr"]) == pytest.approx(12.0 / (((150.0 - 55.0) / 140.0) * 100.0))
    # Iso-FC: |150-150| <= 20 -> gapSpeed + slope * (150-150) = 12.0
    assert float(out.loc["a1", "isoHrSpeedKmh"]) == pytest.approx(12.0)
    assert float(out.loc["a1", "vamMh"]) == pytest.approx(200.0)

    # a2: no distanceEqKm -> distanceKm + ascent*0.01 = 20.5 over 2h
    assert float(out.loc["a2", "gapSpeedKmh"]) == pytest.approx(20.5 / 2.0)
    assert pd.isna(out.loc["a2", "vamMh"])  # ascent < 100 m
    # Iso-FC: |140-150| = 10 <= 20 -> 10.25 + 0.05 * 10
    assert float(out.loc["a2", "isoHrSpeedKmh"]) == pytest.approx(10.25 + 0.5)


def test_compute_activity_progression_metrics_iso_hr_distance_guard() -> None:
    df = pd.DataFrame(
        [{"activityId": "far", "distanceKm": 10.0, "movingSec": 3600.0, "ascentM": 0.0, "avgHr": 100.0}]
    )
    out = compute_activity_progression_metrics(df, sport_hr_slope=0.05, target_hr=150.0)
    # |100 - 150| = 50 > 20 bpm -> Iso-FC must be NaN (not extrapolated).
    assert pd.isna(out.iloc[0]["isoHrSpeedKmh"])


def _trend_df(
    values: List[float], *, start: str = "2025-01-01", step_days: float = 10.0, sport: str = "RUN"
) -> pd.DataFrame:
    dates = pd.to_datetime(start) + pd.to_timedelta(np.arange(len(values)) * step_days, unit="D")
    return pd.DataFrame(
        {
            "activityId": [f"a{i}" for i in range(len(values))],
            "startTime": dates.strftime("%Y-%m-%dT08:00:00Z"),
            "sport": sport,
            "gapSpeedKmh": values,
            "avgHr": values,
        }
    )


def test_longitudinal_trend_insufficient_when_too_few() -> None:
    df = _trend_df([10.0, 10.5, 11.0, 11.5])  # n=4 < 5
    trend = compute_longitudinal_trend(df, "gapSpeedKmh")
    assert trend["n"] == 4
    assert trend["direction"] == "insufficient"
    assert trend["significant"] is False
    assert trend["slope_per_month"] is None


def test_longitudinal_trend_rising_series_improving_significant() -> None:
    # Clean linear rise over 90 days (n=10, span >= 56 days).
    days = np.arange(10) * 10.0
    values = (10.0 + 0.02 * days).tolist()
    df = _trend_df(values, step_days=10.0)
    trend = compute_longitudinal_trend(df, "gapSpeedKmh", current_activity_id="a9")
    assert trend["n"] == 10
    assert trend["span_days"] >= 56.0
    assert trend["significant"] is True
    assert trend["direction"] == "improving"
    assert trend["slope_per_month"] is not None and trend["slope_per_month"] > 0
    assert trend["ci_low"] is not None and trend["ci_low"] > 0  # CI excludes 0
    assert trend["delta_vs_first_pct"] == pytest.approx((values[-1] - values[0]) / values[0] * 100.0, rel=1e-6)
    assert trend["is_pr"] is True  # current = last = max
    assert len(trend["trend_x"]) == 2 and len(trend["trend_y"]) == 2


def test_longitudinal_trend_lower_is_better_avg_hr() -> None:
    # HR declining over 90 days: lower is better -> improving.
    days = np.arange(10) * 10.0
    values = (155.0 - 0.05 * days).tolist()
    df = _trend_df(values, step_days=10.0)
    trend = compute_longitudinal_trend(df, "avgHr", current_activity_id="a9")
    assert trend["significant"] is True
    assert trend["direction"] == "improving"
    assert trend["slope_per_month"] < 0
    assert trend["lower_is_better"] is True


def test_longitudinal_trend_stable_when_ci_crosses_zero() -> None:
    # Deterministic oscillating series: no trend, CI includes 0.
    values = [10.0, 12.0, 9.0, 11.0, 10.0, 12.0, 9.0, 11.0, 10.0, 12.0]
    df = _trend_df(values, step_days=10.0)
    trend = compute_longitudinal_trend(df, "gapSpeedKmh")
    assert trend["n"] == 10
    assert trend["significant"] is False
    assert trend["direction"] == "stable"


def test_longitudinal_trend_short_span_insufficient() -> None:
    # n=8 but span only 21 days < 56 -> insufficient.
    df = _trend_df([10.0 + 0.1 * i for i in range(8)], step_days=3.0)
    trend = compute_longitudinal_trend(df, "gapSpeedKmh")
    assert trend["n"] == 8
    assert trend["direction"] == "insufficient"
    assert trend["significant"] is False


# ----------------------------------------------------------------------
# Service end-to-end (tmp DuckDB store, synthetic data)
# ----------------------------------------------------------------------
def _seed_service_store(api: Any, *, n_far: int = 92) -> Dict[str, Any]:
    """Seed athlete, settings, ~100 activities and their route fingerprints."""
    athlete_id = "ath-1"
    api.store.write_csv(
        "athlete.csv",
        pd.DataFrame([{"athleteId": athlete_id, "name": "Pierre", "hrRest": 55.0, "hrMax": 195.0}]),
    )
    api.store.write_csv("settings.csv", pd.DataFrame([{"coachId": "coach-1", "distanceEqFactor": 0.01}]))

    base_date = pd.Timestamp("2025-01-01T08:00:00Z")
    activities: List[Dict[str, Any]] = []
    fingerprints: List[Dict[str, Any]] = []

    def add_activity(
        aid: str,
        sport: str,
        center: Tuple[float, float],
        *,
        dist: float,
        ascent: float,
        moving: float,
        hr: float,
        day_offset: float,
        reverse: bool = False,
        noise: float = 4.0,
        seed: int = 0,
    ) -> None:
        lat, lon = _loop_track(center, reverse=reverse, noise_m=noise, seed=seed)
        activities.append(
            {
                "activityId": aid,
                "athleteId": athlete_id,
                "source": "strava",
                "sportType": sport,
                "name": f"Sortie {aid}",
                "startTime": (base_date + pd.Timedelta(days=day_offset)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "distanceKm": dist,
                "elapsedSec": moving,
                "movingSec": moving,
                "ascentM": ascent,
                "avgHr": hr,
                "hasTimeseries": False,
                "polyline": "",
            }
        )
        fp = build_route_fingerprint(aid, sport, ts_df=_ts_df(lat, lon))
        if fp is not None:
            fingerprints.append(fp)

    # Target: RUN loop A, 10 km / 200 m D+ / 1 h / 150 bpm.
    add_activity(
        "target", "Run", CENTER_A, dist=10.0, ascent=200.0, moving=3600.0, hr=150.0, day_offset=120.0, seed=100
    )
    # 8 comparable RUN on loop A (2 reversed), spread over 120 days.
    for i in range(8):
        add_activity(
            f"run-a{i}",
            "Run",
            CENTER_A,
            dist=10.0 + 0.2 * ((i % 3) - 1),
            ascent=200.0 + 15.0 * (i % 5) - 30.0,
            moving=3600.0 + 60.0 * (i % 4) - 90.0,
            hr=148.0 + 1.0 * i,  # all within the ±5% HRR band of the 150 bpm target
            day_offset=float(i * 15),
            reverse=(i % 4 == 1),
            seed=200 + i,
        )
    # 1 easy RUN on loop A (same profile, low HR) for the intensity gate.
    add_activity(
        "run-easy", "Run", CENTER_A, dist=10.0, ascent=200.0, moving=3600.0, hr=120.0, day_offset=60.0, seed=300
    )
    # 1 RIDE on the IDENTICAL loop A GPS (cross-sport must never match).
    add_activity(
        "ride-1", "Ride", CENTER_A, dist=10.0, ascent=200.0, moving=3600.0, hr=150.0, day_offset=30.0, seed=100
    )
    # n_far RUN on loop B (far away, different profile: 18 km / 600 m D+).
    for i in range(n_far):
        add_activity(
            f"run-b{i}",
            "Run",
            CENTER_B,
            dist=18.0 + 0.5 * (i % 5),
            ascent=600.0,
            moving=5400.0,
            hr=140.0 + (i % 7),
            day_offset=float(i % 110),
            seed=400 + i,
        )

    api.store.write_csv("activities.csv", pd.DataFrame(activities))
    api.store.write_activity_dataset_batch(
        "route_fingerprints", pd.DataFrame(fingerprints), replace_all=True
    )
    return {"athlete_id": athlete_id, "n_activities": len(activities), "n_fingerprints": len(fingerprints)}


def test_service_find_similar_end_to_end_and_latency(tmp_path: Path) -> None:
    """End-to-end find_similar: strict sport gate, modes, intensity, < 50 ms."""
    api = create_core_api(_make_config(tmp_path), auto_migrate=False)
    try:
        seed = _seed_service_store(api)
        assert seed["n_fingerprints"] >= 100
        svc = SimilarActivitiesService(api)

        # Warm-up (parquet metadata load), then measured calls.
        warm = svc.find_similar(seed["athlete_id"], "target", mode="both")
        assert warm["current"]["activityId"] == "target"

        # Best of 3: other programs on the machine can slow down a single run
        wall_ms = query_ms = math.inf
        for _ in range(3):
            t0 = time.perf_counter()
            result = svc.find_similar(seed["athlete_id"], "target", mode="both")
            wall_ms = min(wall_ms, (time.perf_counter() - t0) * 1000.0)
            query_ms = min(query_ms, float(result["query_ms"]))
        print(f"\n[BENCH] find_similar both ({seed['n_fingerprints']} fingerprints): "
              f"query={query_ms:.1f} ms wall={wall_ms:.1f} ms")
        assert query_ms < 50.0, f"find_similar too slow: {query_ms:.1f} ms"
        assert wall_ms < 50.0, f"find_similar wall too slow: {wall_ms:.1f} ms"

        matches = result["matches"]
        comparable = matches[~matches["isCurrent"]]
        matched_ids = set(comparable["activityId"])

        # The 8 loop-A RUNs + easy RUN match (geo AND/OR profile); far loop-B RUNs don't.
        assert {f"run-a{i}" for i in range(8)}.issubset(matched_ids)
        assert "run-easy" in matched_ids
        assert not any(aid.startswith("run-b") for aid in matched_ids)
        # Cross-sport hard gate: RIDE on identical GPS never matches.
        assert "ride-1" not in matched_ids

        # Badges & direction present in "both" mode.
        assert "matchBadge" in comparable.columns
        assert "geoBadge" in comparable.columns
        assert "profileMatch" in comparable.columns
        assert "direction" in comparable.columns
        assert "similarityScore" in comparable.columns
        both_badges = comparable["matchBadge"].str.contains("Parcours").sum()
        assert both_badges >= 8
        reversed_rows = comparable[comparable["direction"] == "reversed"]
        assert len(reversed_rows) >= 2  # the 2 reversed loop-A outings detected

        # Trends computed with honest insufficiency guards.
        assert "gapSpeedKmh" in result["trends"]
        assert result["trends"]["gapSpeedKmh"]["n"] >= 9
        assert "comparability_note" in result and "RUN" in result["comparability_note"]

        # Mode "geo": only geo matches, no profile-only rows.
        geo = svc.find_similar(seed["athlete_id"], "target", mode="geo")
        geo_ids = set(geo["matches"][~geo["matches"]["isCurrent"]]["activityId"])
        assert "run-easy" in geo_ids  # same GPS loop
        assert all(str(b).startswith("Parcours") for b in geo["matches"][~geo["matches"]["isCurrent"]]["geoBadge"])

        # Mode "profile" + intensity gate: easy outing filtered out at ±5% HRR.
        prof_off = svc.find_similar(seed["athlete_id"], "target", mode="profile", same_intensity=False)
        prof_off_ids = set(prof_off["matches"][~prof_off["matches"]["isCurrent"]]["activityId"])
        assert "run-easy" in prof_off_ids
        prof_on = svc.find_similar(seed["athlete_id"], "target", mode="profile", same_intensity=True, hrr_band=0.05)
        prof_on_ids = set(prof_on["matches"][~prof_on["matches"]["isCurrent"]]["activityId"])
        assert "run-easy" not in prof_on_ids
        assert {f"run-a{i}" for i in range(8)}.issubset(prof_on_ids)  # HR close to target
        assert "ride-1" not in prof_on_ids
    finally:
        api.close()


def test_service_cross_sport_zero_matches_on_identical_gps(tmp_path: Path) -> None:
    """RUN target vs RIDE candidate on the exact same GPS track -> 0 matches."""
    api = create_core_api(_make_config(tmp_path), auto_migrate=False)
    try:
        api.store.write_csv(
            "athlete.csv",
            pd.DataFrame([{"athleteId": "ath-1", "name": "P", "hrRest": 55.0, "hrMax": 195.0}]),
        )
        lat, lon = _loop_track(CENTER_A, seed=7)
        acts = pd.DataFrame(
            [
                {
                    "activityId": "run-1",
                    "athleteId": "ath-1",
                    "sportType": "Run",
                    "name": "Run loop",
                    "startTime": "2025-03-01T08:00:00Z",
                    "distanceKm": 10.0,
                    "movingSec": 3600.0,
                    "ascentM": 200.0,
                    "avgHr": 150.0,
                },
                {
                    "activityId": "ride-1",
                    "athleteId": "ath-1",
                    "sportType": "Ride",
                    "name": "Ride same loop",
                    "startTime": "2025-03-02T08:00:00Z",
                    "distanceKm": 10.0,
                    "movingSec": 3600.0,
                    "ascentM": 200.0,
                    "avgHr": 150.0,
                },
            ]
        )
        api.store.write_csv("activities.csv", acts)
        fps = [
            build_route_fingerprint("run-1", "Run", ts_df=_ts_df(lat, lon)),
            build_route_fingerprint("ride-1", "Ride", ts_df=_ts_df(lat, lon)),
        ]
        api.store.write_activity_dataset_batch("route_fingerprints", pd.DataFrame(fps), replace_all=True)

        svc = SimilarActivitiesService(api)
        for mode in ("geo", "profile", "both"):
            result = svc.find_similar("ath-1", "run-1", mode=mode)
            comparable = result["matches"][~result["matches"]["isCurrent"]]
            assert len(comparable) == 0, f"mode={mode} matched cross-sport activity"
    finally:
        api.close()


def test_service_ensure_fingerprints_incremental_and_force(tmp_path: Path) -> None:
    api = create_core_api(_make_config(tmp_path), auto_migrate=False)
    try:
        api.store.write_csv(
            "athlete.csv",
            pd.DataFrame([{"athleteId": "ath-1", "name": "P", "hrRest": 55.0, "hrMax": 195.0}]),
        )
        lat, lon = _loop_track(CENTER_A, seed=11)
        # Timeseries dataset present -> fingerprint built from GPS streams.
        ts = pd.DataFrame(
            {
                "activityId": "a1",
                "timestamp": pd.date_range("2025-01-01T08:00:00Z", periods=len(lat), freq="10s"),
                "lat": lat,
                "lon": lon,
                "hr": 150,
                "paceKmh": 10.0,
                "elevationM": 500.0,
            }
        )
        api.store.write_activity_dataset_batch("timeseries", ts, replace_all=True)
        api.store.write_csv(
            "activities.csv",
            pd.DataFrame(
                [
                    {
                        "activityId": "a1",
                        "athleteId": "ath-1",
                        "sportType": "Run",
                        "name": "A1",
                        "startTime": "2025-01-01T08:00:00Z",
                        "distanceKm": 5.0,
                        "movingSec": 1800.0,
                        "ascentM": 100.0,
                        "avgHr": 150.0,
                        "polyline": "",
                    }
                ]
            ),
        )
        svc = SimilarActivitiesService(api)
        fp = svc.ensure_fingerprints("ath-1")
        assert len(fp) == 1
        assert fp.iloc[0]["activityId"] == "a1"
        assert fp.iloc[0]["sport"] == "RUN"

        # Incremental: second call builds nothing new (idempotent).
        fp2 = svc.ensure_fingerprints("ath-1")
        assert len(fp2) == 1

        # Force rebuild works and preserves row count.
        fp3 = svc.ensure_fingerprints("ath-1", force=True)
        assert len(fp3) == 1
    finally:
        api.close()


def test_service_list_recurring_routes(tmp_path: Path) -> None:
    api = create_core_api(_make_config(tmp_path), auto_migrate=False)
    try:
        seed = _seed_service_store(api, n_far=6)
        svc = SimilarActivitiesService(api)
        routes = svc.list_recurring_routes(seed["athlete_id"])
        assert not routes.empty
        expected_cols = {
            "routeClusterId", "sport", "count", "name", "firstEfGap",
            "lastEfGap", "efDeltaPct", "activity_ids",
        }
        assert expected_cols.issubset(routes.columns)
        # Loop A cluster: target + 8 run-a + run-easy = 10 RUN outings.
        run_a = routes[routes["routeClusterId"].str.startswith("RUN_")]
        assert not run_a.empty
        assert int(run_a["count"].max()) >= 10
        # RIDE singleton -> no RIDE cluster (only 1 ride activity).
        assert not routes["routeClusterId"].str.startswith("RIDE_").any()
        # Sport filter.
        filtered = svc.list_recurring_routes(seed["athlete_id"], sport="RUN")
        assert set(filtered["sport"].unique()) == {"RUN"}
        # activity_ids lists are consistent with count.
        for _, row in routes.iterrows():
            assert len(row["activity_ids"]) == int(row["count"])
    finally:
        api.close()


def test_service_on_activities_imported_hook_fail_safe(tmp_path: Path) -> None:
    """EventBus hook increments fingerprints for imported ids and never raises."""
    from core.events import ActivitiesImported
    from modules.similar_activities.slots import on_activities_imported

    api = create_core_api(_make_config(tmp_path), auto_migrate=False)
    try:
        api.store.write_csv(
            "athlete.csv",
            pd.DataFrame([{"athleteId": "ath-1", "name": "P", "hrRest": 55.0, "hrMax": 195.0}]),
        )
        lat, lon = _loop_track(CENTER_A, seed=21)
        api.store.write_csv(
            "activities.csv",
            pd.DataFrame(
                [
                    {
                        "activityId": "new-1",
                        "athleteId": "ath-1",
                        "sportType": "Run",
                        "name": "New",
                        "startTime": "2025-01-01T08:00:00Z",
                        "distanceKm": 8.0,
                        "movingSec": 2400.0,
                        "ascentM": 150.0,
                        "avgHr": 145.0,
                        "polyline": _encode_polyline(lat, lon),
                    }
                ]
            ),
        )
        event = ActivitiesImported(athlete_id="ath-1", activity_ids=("new-1",), source="strava")
        on_activities_imported(api, event)  # must not raise
        svc = SimilarActivitiesService(api)
        fp = svc.ensure_fingerprints("ath-1")
        assert len(fp) == 1
        assert fp.iloc[0]["activityId"] == "new-1"

        # Fail-safe: bogus event / missing data never raises.
        on_activities_imported(api, ActivitiesImported(athlete_id="ghost", activity_ids=("x",), source="test"))
        on_activities_imported(api, SimpleNamespace())  # not an ActivitiesImported
    finally:
        api.close()


# ----------------------------------------------------------------------
# ECharts JSON safety
# ----------------------------------------------------------------------
def _sample_matches() -> pd.DataFrame:
    days = pd.to_datetime("2025-01-01") + pd.to_timedelta(np.arange(8) * 12.0, unit="D")
    return pd.DataFrame(
        {
            "activityId": [f"m{i}" for i in range(8)],
            "name": [f"Sortie {i}" for i in range(8)],
            "startTime": days.strftime("%Y-%m-%dT08:00:00Z"),
            "sport": "RUN",
            "distanceKm": 10.0 + np.arange(8) * 0.1,
            "ascentM": 200.0,
            "movingSec": 3600.0,
            "avgHr": 150.0 - np.arange(8) * 0.5,
            "gapSpeedKmh": 10.0 + np.arange(8) * 0.05,
            "speedKmh": 9.5 + np.arange(8) * 0.05,
            "hrr": 0.68 - np.arange(8) * 0.004,
            "efGap": 0.067 + np.arange(8) * 0.001,
            "efHrr": 9.8 + np.arange(8) * 0.1,
            "isoHrSpeedKmh": 10.1 + np.arange(8) * 0.05,
            "vamMh": 200.0,
            "paHrPct": [2.0, 4.0, 6.0, 8.0, 12.0, 3.0, np.nan, 5.0],
            "geoBadge": ["Parcours identique"] * 8,
            "direction": ["same"] * 8,
            "profileMatch": [True] * 8,
            "profileScore": [92.0] * 8,
            "geoScore": [90.0] * 8,
            "similarityScore": [91.0] * 8,
            "matchBadge": ["Parcours identique + Profil similaire"] * 8,
            "isCurrent": [False] * 7 + [True],
        }
    )


def _assert_echarts_contract(opt: Dict[str, Any]) -> None:
    dumped = json.dumps(opt, allow_nan=False)
    assert "NaN" not in dumped
    assert opt["tooltip"]["confine"] is True
    assert opt["grid"]["containLabel"] is True
    zoom_types = {z["type"] for z in opt.get("dataZoom", [])}
    assert "inside" not in zoom_types


def test_echarts_builders_json_safety() -> None:
    matches = _sample_matches()
    trend = compute_longitudinal_trend(matches, "gapSpeedKmh", current_activity_id="m7")

    opt_prog = build_progression_chart_option(matches, "m7", "gapSpeedKmh", "Vitesse éq. Minetti", trend)
    _assert_echarts_contract(opt_prog)
    assert len(opt_prog["series"]) >= 2  # line + current-activity highlight
    assert any(s.get("markLine") for s in opt_prog["series"]) == bool(trend["significant"])

    opt_shift = build_speed_vs_hr_shift_option(matches, "m7")
    _assert_echarts_contract(opt_shift)
    names = {s["name"] for s in opt_shift["series"]}
    assert "Séance actuelle" in names
    assert {"Ancien", "Intermédiaire", "Récent"}.issubset(names)

    opt_dec = build_decoupling_bar_option(matches, "m7")
    _assert_echarts_contract(opt_dec)
    bars = opt_dec["series"][0]["data"]
    assert len(bars) == 7  # NaN paHrPct dropped
    colors = {b["itemStyle"]["color"] for b in bars}
    assert colors.issubset({"#10B981", "#FBBF24", "#FB7185"})

    # Empty inputs must still produce valid options.
    empty = pd.DataFrame()
    _assert_echarts_contract(build_progression_chart_option(empty, None, "gapSpeedKmh", "X", None))
    _assert_echarts_contract(build_speed_vs_hr_shift_option(empty, None))
    _assert_echarts_contract(build_decoupling_bar_option(empty, None))


# ----------------------------------------------------------------------
# Architectural invariants (self-contained; mirrors global contract tests)
# ----------------------------------------------------------------------
def test_module_architectural_invariants() -> None:
    """GPL headers, import isolation, page size, banned Streamlit patterns, ECharts-only."""
    allowed_project_roots = {"core", "persistence", "services", "utils"}
    forbidden_viz = {"altair", "matplotlib", "plotly"}
    banned_patterns = (
        "use_container_width",
        'scope="fragment"',
        "scope='fragment'",
        "fillna(method",
        "datetime.utcnow",
        ".utcnow()",
    )
    py_files = sorted(p for p in MODULE_DIR.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(py_files) >= 8
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: GPL-3.0-or-later" in text, f"Missing GPL header: {py_file}"
        for pattern in banned_patterns:
            assert pattern not in text, f"Banned pattern {pattern!r} in {py_file}"
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                root = name.split(".")[0]
                assert root not in forbidden_viz, f"Forbidden viz lib {name} in {py_file}"
                if root == "modules":
                    parts = name.split(".")
                    assert len(parts) >= 2 and parts[1] == "similar_activities", (
                        f"Cross-module import {name} in {py_file}"
                    )
                elif root in {"core", "persistence", "services", "utils", "widgets", "ui"}:
                    assert root in allowed_project_roots, f"Disallowed project import {name} in {py_file}"

    # Page hard contract: <= 240 lines (global architecture test allows 250).
    page_lines = len((MODULE_DIR / "page.py").read_text(encoding="utf-8").splitlines())
    assert page_lines <= 240, f"page.py has {page_lines} lines (> 240)"

    # Telemetry features registered in core catalog.
    telemetry_text = (REPO_ROOT / "core" / "telemetry.py").read_text(encoding="utf-8")
    for feature in ("page.similar_activities", "similar.mode_change", "similar.recompute_fingerprints"):
        assert feature in telemetry_text


def test_manifest_contract() -> None:
    from core.modules.contract import ModuleManifest
    from modules.similar_activities.manifest import MANIFEST

    assert isinstance(MANIFEST, ModuleManifest)
    assert MANIFEST.id == "similar_activities"
    assert MANIFEST.category == "analysis"
    assert MANIFEST.depends_on == ("activities",)
    assert [p.page_id for p in MANIFEST.pages] == ["similar_activities"]
    assert MANIFEST.pages[0].url_path == "similar"
    assert [s.slot for s in MANIFEST.slots] == ["activity.detail.tabs"]
    assert MANIFEST.slots[0].order == 55
    assert len(MANIFEST.hooks) == 1


# ----------------------------------------------------------------------
# AppTest renders (page + activity tab)
# ----------------------------------------------------------------------
def _apptest_script(tmp_path: Path, body: str) -> str:
    return f"""
from pathlib import Path
import pandas as pd
import streamlit as st
from types import SimpleNamespace
from core.api import create_core_api
from core.config import Config

tmp = Path({str(tmp_path)!r})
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
st.session_state["app_config"] = cfg
st.session_state["_page_map"] = {{}}
try:
{body}
finally:
    api.close()
"""


def _seed_apptest_store(tmp_path: Path) -> None:
    api = create_core_api(_make_config(tmp_path), auto_migrate=False)
    try:
        _seed_service_store(api, n_far=4)
        # One long timeseries so Pa:HR decoupling renders in the tab.
        n = 3600
        t = np.arange(n, dtype=float)
        lat, lon = _loop_track(CENTER_A, n=n, seed=100)
        ts = pd.DataFrame(
            {
                "activityId": "target",
                "timestamp": pd.to_datetime("2025-05-01T08:00:00Z") + pd.to_timedelta(t, unit="s"),
                "hr": np.where(t < n / 2, 150.0, 158.0),
                "paceKmh": 10.0,
                "elevationM": 500.0 + 60.0 * np.sin(2.0 * np.pi * t / 1800.0),
                "lat": lat,
                "lon": lon,
            }
        )
        api.store.write_activity_dataset_batch("timeseries", ts, replace_all=True)
    finally:
        api.close()


def test_apptest_render_page_and_tab(tmp_path: Path) -> None:
    """Headless AppTest: both render_similar_activities_page and the detail tab."""
    from streamlit.testing.v1 import AppTest

    _seed_apptest_store(tmp_path)
    body = """
    from modules.similar_activities.page import render_similar_activities_page
    from modules.similar_activities.slots import render_similar_activities_tab
    render_similar_activities_page(api)
    detail = SimpleNamespace(athlete_id="ath-1")
    render_similar_activities_tab(api, {"activity_id": "target", "detail": detail, "timeseries_df": pd.DataFrame()})
    render_similar_activities_tab(
        api, {"activity_id": "unknown-activity", "detail": detail, "timeseries_df": pd.DataFrame()}
    )
"""
    at = AppTest.from_string(_apptest_script(tmp_path, body), default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest raised: {at.exception}"
