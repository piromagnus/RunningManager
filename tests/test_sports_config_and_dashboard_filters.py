"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Tests for unified sport normalization (merging case/spacing/provider variants),
default analytics sport config (env + Settings), filtered-sports histogram, and
Dashboard time + sport filter propagation across all tabs (Load, PMC, REDI,
HR Zones, Speed Profile).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from core.api import create_core_api
from core.config import Config, load_config
from core.sports import (
    DEFAULT_ANALYTICS_SPORTS,
    build_filtered_out_sports_summary,
    build_sport_filtered_daily_metrics,
    load_configured_default_sports,
    normalize_sport_type,
    save_configured_default_sports,
)
from core.ui.echarts import build_filtered_sports_histogram_option
from modules import all_module_manifests
from modules.activities.service import FastActivityFeedService
from modules.dashboard.charts import build_pmc_option, build_redi_option
from modules.hr_zones.slots import filter_dashboard_hr_zones_df
from modules.speed_profile.slots import filter_dashboard_speed_activities_df
from persistence.repositories import ActivitiesMetricsRepo, ActivitiesRepo, AthletesRepo
from services.analytics_service import AnalyticsService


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


def test_sport_normalization_merges_case_spacing_and_provider_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exact 6 defaults requested: run, trail running, cycling, backcountry skiing, soccer, hiking
    assert DEFAULT_ANALYTICS_SPORTS == (
        "RUN",
        "TRAIL_RUN",
        "RIDE",
        "BACKCOUNTRY_SKI",
        "SOCCER",
        "HIKE",
    )

    # Identical sports with different cases / spaces / underscores / provider names merge cleanly
    for variant in (
        "BackcountrySki",
        "BACKCOUNTRY_SKI",
        "back country ski",
        "Back Country Skiing",
        "backcountry_skiing",
        "Ski Touring",
    ):
        assert normalize_sport_type(variant) == "BACKCOUNTRY_SKI"

    for variant in ("Run", "RUN", "running", "street_running"):
        assert normalize_sport_type(variant) == "RUN"
    for variant in ("TrailRun", "TRAIL_RUN", "trail_running", "Trail Running"):
        assert normalize_sport_type(variant) == "TRAIL_RUN"
    for variant in ("Ride", "RIDE", "VirtualRide", "cycling", "road_biking", "mountain_biking"):
        assert normalize_sport_type(variant) == "RIDE"
    for variant in ("Hike", "HIKE", "hiking", "walking"):
        assert normalize_sport_type(variant) == "HIKE"
    for variant in ("Soccer", "SOCCER", "soccer", "football"):
        assert normalize_sport_type(variant) == "SOCCER"
    assert normalize_sport_type("AlpineSki") == "ALPINE_SKI"
    assert normalize_sport_type("RESORT_SKIING") == "ALPINE_SKI"
    assert normalize_sport_type("WeightTraining") == "STRENGTH_TRAINING"
    assert normalize_sport_type("STRENGTH_TRAINING") == "STRENGTH_TRAINING"
    assert normalize_sport_type("Swim") == "SWIM"
    assert normalize_sport_type("LAP_SWIMMING") == "SWIM"

    # Config env override works
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEFAULT_ANALYTICS_SPORTS", "run, back country ski, Soccer")
    cfg = load_config()
    assert cfg.default_analytics_sports == ("RUN", "BACKCOUNTRY_SKI", "SOCCER")

    # Settings persistence overrides Config defaults
    api = create_core_api(cfg, auto_migrate=False)
    try:
        assert load_configured_default_sports(api) == ["RUN", "BACKCOUNTRY_SKI", "SOCCER"]
        save_configured_default_sports(api, ["Run", "TrailRun", "Back Country Ski", "Hike"])
        assert load_configured_default_sports(api) == ["RUN", "TRAIL_RUN", "BACKCOUNTRY_SKI", "HIKE"]
    finally:
        api.close()


def test_analytics_merges_sports_filters_defaults_and_builds_excluded_histogram(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    api = create_core_api(cfg, auto_migrate=False)
    try:
        today = dt.date.today()
        d1 = (today - dt.timedelta(days=5)).isoformat()
        d2 = (today - dt.timedelta(days=3)).isoformat()

        acts_repo = ActivitiesRepo(api.store)
        metrics_repo = ActivitiesMetricsRepo(api.store)

        sample_rows = [
            ("a1", "BackcountrySki", "BACKCOUNTRY_SKI", d1, 10.0, 50.0, 3600),
            ("a2", "BACKCOUNTRY_SKI", "BACKCOUNTRY_SKI", d2, 12.0, 60.0, 4200),
            # Legacy row where Soccer had category="OTHER" must still match SOCCER!
            ("a3", "Soccer", "OTHER", d2, 6.0, 80.0, 5400),
            # Excluded sports (should appear merged in filtered-out histogram)
            ("a4", "AlpineSki", "OTHER", d1, 20.0, 30.0, 7200),
            ("a5", "RESORT_SKIING", "OTHER", d2, 18.0, 25.0, 7200),
            ("a6", "RockClimbing", "OTHER", d2, 0.0, 20.0, 3600),
        ]
        for aid, stype, cat, d_str, dist, trimp, sec in sample_rows:
            acts_repo.create(
                {
                    "activityId": aid,
                    "athleteId": "ath-1",
                    "source": "strava",
                    "sportType": stype,
                    "name": f"Act {aid}",
                    "startTime": f"{d_str}T09:00:00Z",
                    "distanceKm": dist,
                    "elapsedSec": sec,
                    "movingSec": sec,
                    "ascentM": 100.0,
                }
            )
            metrics_repo.create(
                {
                    "activityId": aid,
                    "athleteId": "ath-1",
                    "startDate": d_str,
                    "sportType": stype,
                    "category": cat,
                    "source": "strava",
                    "distanceKm": dist,
                    "timeSec": sec,
                    "ascentM": 100.0,
                    "distanceEqKm": dist + 1.0,
                    "trimp": trimp,
                    "avgHr": 145.0,
                }
            )

        # Feed merges BackcountrySki + BACKCOUNTRY_SKI and AlpineSki + RESORT_SKIING
        feed_svc = FastActivityFeedService(api.store)
        feed_df = feed_svc.get_feed_df("ath-1")
        assert set(feed_df["sportType"].unique()) == {
            "BACKCOUNTRY_SKI",
            "SOCCER",
            "ALPINE_SKI",
            "ROCK_CLIMBING",
        }

        # Analytics filtered by DEFAULT_ANALYTICS_SPORTS includes BACKCOUNTRY_SKI + SOCCER only
        ana_svc = AnalyticsService(api.store)
        daily = ana_svc.daily_range(
            athlete_id="ath-1",
            metric_label="Trimp",
            selected_types=DEFAULT_ANALYTICS_SPORTS,
            start_date=today - dt.timedelta(days=10),
            end_date=today,
        )
        assert float(daily["actual_value"].sum()) == pytest.approx(50.0 + 60.0 + 80.0)

        # Filtered-out sports summary & histogram merge AlpineSki + RESORT_SKIING -> 2 ALPINE_SKI + 1 ROCK_CLIMBING
        all_m = metrics_repo.list(athleteId="ath-1")
        excluded = build_filtered_out_sports_summary(
            all_m,
            DEFAULT_ANALYTICS_SPORTS,
            start_date=today - dt.timedelta(days=10),
            end_date=today,
        )
        assert dict(zip(excluded["sport"], excluded["count"])) == {"ALPINE_SKI": 2, "ROCK_CLIMBING": 1}
        opt = build_filtered_sports_histogram_option(excluded)
        assert opt["xAxis"]["data"] == ["Ski alpin", "Escalade"]
        assert [b["value"] for b in opt["series"][0]["data"]] == [2, 1]
    finally:
        api.close()


def test_dashboard_time_and_sport_filters_apply_across_all_tabs() -> None:
    """Shift-left check: Dashboard time window + sport selection apply to Load, PMC, REDI,
    HR Zones borders, and Speed Profile activities (no unfiltered leakage)."""
    today = dt.date.today()
    old_date = (today - dt.timedelta(days=120)).isoformat()
    recent_date = (today - dt.timedelta(days=10)).isoformat()
    cutoff = today - dt.timedelta(days=30)

    metrics_df = pd.DataFrame(
        [
            {
                "activityId": "old-run",
                "athleteId": "ath-1",
                "startDate": old_date,
                "sportType": "Run",
                "category": "RUN",
                "distanceKm": 15.0,
                "distanceEqKm": 16.0,
                "trimp": 120.0,
                "timeSec": 4500.0,
                "hrZone_z1_upper": 135.0,
            },
            {
                "activityId": "recent-soccer",
                "athleteId": "ath-1",
                "startDate": recent_date,
                "sportType": "Soccer",
                "category": "OTHER",
                "distanceKm": 7.0,
                "distanceEqKm": 7.0,
                "trimp": 90.0,
                "timeSec": 5400.0,
                "hrZone_z1_upper": 138.0,
            },
            {
                "activityId": "recent-climb",
                "athleteId": "ath-1",
                "startDate": recent_date,
                "sportType": "RockClimbing",
                "category": "OTHER",
                "distanceKm": 0.0,
                "distanceEqKm": 0.0,
                "trimp": 40.0,
                "timeSec": 3600.0,
                "hrZone_z1_upper": 120.0,
            },
        ]
    )

    # 1. Daily load filters sports (includes RUN + SOCCER, excludes ROCK_CLIMBING)
    full_daily = build_sport_filtered_daily_metrics(metrics_df, DEFAULT_ANALYTICS_SPORTS)
    assert float(full_daily["trimp"].sum()) == pytest.approx(120.0 + 90.0)

    # 2. PMC & REDI compute warm-up on full_daily, then slice strictly to >= cutoff
    pmc_opt = build_pmc_option(full_daily, load_col="trimp", start_date=cutoff.isoformat(), end_date=today.isoformat())
    redi_opt = build_redi_option(
        full_daily, load_col="trimp", start_date=cutoff.isoformat(), end_date=today.isoformat()
    )
    assert min(pmc_opt["xAxis"]["data"]) >= cutoff.isoformat()
    assert min(redi_opt["xAxis"]["data"]) >= cutoff.isoformat()
    # CTL at start of 30d window must retain warm-up from old_date (> 0)
    ctl_series = next(s for s in pmc_opt["series"] if "CTL" in s["name"])
    assert ctl_series["data"][0] > 0

    # 3. Dashboard HR Zones tab filters BOTH time window and sports
    hrz_filtered = filter_dashboard_hr_zones_df(
        metrics_df,
        athlete_id="ath-1",
        start_date=cutoff,
        end_date=today,
        selected_sports=DEFAULT_ANALYTICS_SPORTS,
    )
    assert hrz_filtered["activityId"].tolist() == ["recent-soccer"]

    # 4. Dashboard Speed Profile tab filters BOTH time window and sports
    acts_df = pd.DataFrame(
        [
            {"activityId": "old-run", "athleteId": "ath-1", "sportType": "Run", "startTime": f"{old_date}T08:00:00Z"},
            {
                "activityId": "recent-soccer",
                "athleteId": "ath-1",
                "sportType": "Soccer",
                "startTime": f"{recent_date}T18:00:00Z",
            },
            {
                "activityId": "recent-climb",
                "athleteId": "ath-1",
                "sportType": "RockClimbing",
                "startTime": f"{recent_date}T19:00:00Z",
            },
        ]
    )
    sp_filtered = filter_dashboard_speed_activities_df(
        acts_df,
        athlete_id="ath-1",
        start_date=cutoff,
        end_date=today,
        selected_sports=DEFAULT_ANALYTICS_SPORTS,
    )
    assert sp_filtered["activityId"].tolist() == ["recent-soccer"]


def test_dashboard_and_analytics_render_end_to_end_via_apptest(tmp_path: Path) -> None:
    """Headless AppTest ensures Dashboard & Analytics pages render with zero exceptions."""
    from streamlit.testing.v1 import AppTest

    cfg = _make_config(tmp_path)
    api = create_core_api(cfg, auto_migrate=False, manifests=all_module_manifests())
    try:
        AthletesRepo(api.store).create({"athleteId": "ath-1", "name": "Pierre", "hrRest": 50, "hrMax": 190})
        today = dt.date.today()
        d1 = (today - dt.timedelta(days=4)).isoformat()
        for aid, stype, dist, trimp in (
            ("1", "BackcountrySki", 10.0, 75.0),
            ("2", "BACKCOUNTRY_SKI", 8.0, 65.0),
            ("3", "Soccer", 6.0, 85.0),
            ("4", "RockClimbing", 0.0, 25.0),
        ):
            ActivitiesRepo(api.store).create(
                {
                    "activityId": aid,
                    "athleteId": "ath-1",
                    "source": "garmin",
                    "sportType": stype,
                    "name": f"Session {aid}",
                    "startTime": f"{d1}T09:00:00Z",
                    "distanceKm": dist,
                    "elapsedSec": 3600,
                    "movingSec": 3600,
                    "ascentM": 200,
                    "avgHr": 145,
                }
            )
            ActivitiesMetricsRepo(api.store).create(
                {
                    "activityId": aid,
                    "athleteId": "ath-1",
                    "startDate": d1,
                    "sportType": stype,
                    "category": "OTHER",
                    "source": "garmin",
                    "distanceKm": dist,
                    "timeSec": 3600,
                    "ascentM": 200,
                    "distanceEqKm": dist + 2.0,
                    "trimp": trimp,
                    "avgHr": 145,
                }
            )
    finally:
        api.close()

    script = f"""
from pathlib import Path
from core.api import create_core_api
from core.config import Config
from modules import all_module_manifests
from modules.analytics.page import render_analytics_page
from modules.dashboard.page import render_dashboard_page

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
api = create_core_api(cfg, auto_migrate=False, manifests=all_module_manifests())
try:
    render_dashboard_page(api)
    render_analytics_page(api)
finally:
    api.close()
"""
    at = AppTest.from_string(script, default_timeout=15)
    at.run()
    assert not at.exception, f"Dashboard/Analytics raised: {at.exception}"
