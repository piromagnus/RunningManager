"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Data-loss and data-corruption regressions in the DuckDB/Parquet store, sync and repair.

Every test here reproduces a bug that reached real data (447 activities lost their series on 2027-01-01)
or that the audit which followed could reproduce.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
from cryptography.fernet import Fernet

from core.config import Config
from core.ingestion.dedup import ActivityMatchIndex
from core.metrics.fast_rebuild import rebuild_cache_parallel
from core.storage.duckdb_store import DuckDBStore
from modules.activities.detail_tabs import build_laps_table
from persistence.repositories import ActivitiesRepo
from services.activity_datasets import ActivityDatasets
from services.data_integrity_service import DataIntegrityService
from services.duplicate_merge_service import DuplicateMergeService
from services.garmin_import_api import GarminImportService
from services.strava_service import StravaService
from tests.test_garmin_import_api import FakeGarmin


def make_config(root: Path) -> Config:
    return Config(
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=root,
        encryption_key=Fernet.generate_key().decode("ascii"),
        timeseries_dir=root / "timeseries",
        raw_strava_dir=root / "raw" / "strava",
        laps_dir=root / "laps",
        mapbox_token=None,
        metrics_ts_dir=root / "metrics_ts",
        speed_profile_dir=root / "speed_profil",
        n_cluster=3,
        garmin_email="runner@example.com",
        garmin_password="test-password",
        garmin_token_store=root / "garmin_tokens",
    )


@pytest.fixture
def store(tmp_path: Path):
    s = DuckDBStore(tmp_path)
    yield s
    s.close()


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return make_config(tmp_path)


def series(n: int = 5, *, start: str = "2026-05-01T08:00:00", hr: float = 140.0) -> pd.DataFrame:
    stamps = pd.date_range(start, periods=n, freq="s", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": [t.isoformat() for t in stamps],
            "hr": hr + np.arange(n) % 7,
            "paceKmh": 10.0 + np.arange(n) % 3,
            "elevationM": 200.0 + np.arange(n) * 0.1,
            "lat": 45.18 + np.arange(n) * 1e-5,
            "lon": 5.72 + np.arange(n) * 1e-5,
        }
    )


def activity(aid: str, **values: Any) -> dict[str, Any]:
    row = {
        "activityId": aid,
        "athleteId": "a1",
        "source": "garmin",
        "sportType": "RUN",
        "name": f"Run {aid}",
        "startTime": "2026-05-01 10:00:00",
        "distanceKm": 10.0,
        "elapsedSec": 3600,
        "movingSec": 3600,
        "ascentM": 100.0,
        "hasTimeseries": True,
    }
    return {**row, **values}


# --- Delta table and Parquet merge -------------------------------------------------


def _batch_write(s: DuckDBStore) -> None:
    s.write_activity_dataset_batch("timeseries", series().assign(activityId="new"))


def _merge_shards(s: DuckDBStore) -> None:
    shard = s.base_dir / "shard.parquet"
    series().assign(activityId="new", _row_seq=range(5)).to_parquet(shard)
    s.merge_parquet_shards("timeseries", [str(shard)], replace_all=False)


@pytest.mark.parametrize("merge", [_batch_write, _merge_shards], ids=["batch_write", "parquet_shards"])
def test_rows_written_one_by_one_survive_a_batch_write(
    store: DuckDBStore, merge: Callable[[DuckDBStore], None]
) -> None:
    """The 2027-01-01 loss: pending activities were dropped when a sync imported two new ones."""
    store.write_activity_dataset("timeseries", "in_parquet", series(4))
    store.compact_dataset_to_parquet("timeseries")
    store.write_activity_dataset("timeseries", "pending", series(6))
    store.write_activity_dataset("timeseries", "in_parquet", series(3, hr=99.0))  # newer than the Parquet rows

    merge(store)

    assert store.activity_dataset_ids("timeseries") == {"in_parquet", "pending", "new"}
    assert len(store.read_activity_dataset("timeseries", "pending")) == 6
    assert store.read_activity_dataset("timeseries", "in_parquet")["hr"].tolist() == [99.0, 100.0, 101.0]


def test_merge_keeps_points_in_order(store: DuckDBStore) -> None:
    """An unstable sort shuffled the points of 51 activities. Only large datasets show it."""
    n, count = 6000, 40
    frames = [series(n).assign(activityId=f"act{i:03d}", seq=np.arange(n)) for i in range(count)]
    store.write_activity_dataset_batch("timeseries", pd.concat(frames, ignore_index=True))
    store.write_activity_dataset("timeseries", "zlast", series(10).assign(seq=np.arange(10)))
    store.compact_dataset_to_parquet("timeseries")
    for i in range(count):
        assert store.read_activity_dataset("timeseries", f"act{i:03d}")["seq"].is_monotonic_increasing, i


def test_failed_merge_leaves_the_data_untouched(store: DuckDBStore, monkeypatch: pytest.MonkeyPatch) -> None:
    store.write_activity_dataset("timeseries", "a", series(4))
    store.compact_dataset_to_parquet("timeseries")
    store.write_activity_dataset("timeseries", "b", series(4))

    def _fail(*_args: Any) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr("core.storage.duckdb_store.os.replace", _fail)
        with pytest.raises(OSError, match="disk full"):
            store.compact_dataset_to_parquet("timeseries")
    assert store.activity_dataset_ids("timeseries") == {"a", "b"}


def test_indoor_activity_first_does_not_break_gps_of_the_next_one(store: DuckDBStore) -> None:
    store.write_activity_dataset("timeseries", "indoor", series(3).assign(lat=None, lon=None))
    store.write_activity_dataset("timeseries", "outdoor", series(3))
    outdoor = store.read_activity_dataset("timeseries", "outdoor")
    assert outdoor["lat"].tolist() == pytest.approx([45.18, 45.18001, 45.18002])


def test_column_types_follow_the_data(store: DuckDBStore) -> None:
    store.write_activity_dataset("timeseries", "a", series(2).assign(hr=[140, 141]))
    store.write_activity_dataset("timeseries", "b", series(2).assign(hr=[140.5, 141.5], power=[250.0, 260.0]))
    b = store.read_activity_dataset("timeseries", "b")
    assert b["hr"].tolist() == [140.5, 141.5]  # was rounded to the integer type of the first activity
    assert b["power"].tolist() == [250.0, 260.0]  # was stored as text


def test_empty_write_removes_the_activity(store: DuckDBStore) -> None:
    store.write_activity_dataset("climbs", "a", pd.DataFrame({"segmentId": [1, 2]}))
    store.compact_dataset_to_parquet("climbs")
    store.write_activity_dataset("climbs", "a", pd.DataFrame({"segmentId": pd.Series([], dtype="int64")}))
    assert store.read_activity_dataset("climbs", "a").empty  # old Parquet rows used to come back


def test_export_includes_pending_rows(store: DuckDBStore, tmp_path: Path) -> None:
    store.write_activity_dataset("timeseries", "a", series(3))
    store.export_to_csv(tmp_path / "out", include_timeseries=True)
    assert [p.stem for p in (tmp_path / "out").rglob("timeseries/*.csv")] == ["a"]


def test_parallel_upserts_keep_every_row(store: DuckDBStore) -> None:
    store.write_table("links", pd.DataFrame([{"linkId": "0", "v": 0}]))
    threads = [
        threading.Thread(target=store.upsert, args=("links.csv", ["linkId"], {"linkId": str(i), "v": i}))
        for i in range(1, 21)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(store.read_table("links")) == 21


def test_late_evening_activity_keeps_its_day(store: DuckDBStore) -> None:
    store.write_table("activities", pd.DataFrame([activity("1", startTime="2026-01-15 23:51:04")]))
    assert store.read_table("activities")["startTimeUtc"].iloc[0].strftime("%Y-%m-%d") == "2026-01-15"


# --- Detection and repair ---------------------------------------------------------


def _raw_garmin(path: Path, n: int = 4) -> None:
    samples = [{"metrics": [1777622400000 + i * 1000, 140.0 + i]} for i in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "garminActivityDetails": {
                    "metricDescriptors": [
                        {"metricsIndex": 0, "key": "directTimestamp"},
                        {"metricsIndex": 1, "key": "directHeartRate"},
                    ],
                    "activityDetailMetrics": samples,
                }
            }
        ),
        encoding="utf-8",
    )


def test_check_finds_and_repair_fixes_every_problem(store: DuckDBStore, config: Config, tmp_path: Path) -> None:
    _raw_garmin(tmp_path / "raw" / "garmin" / "lost.json")
    store.write_table(
        "activities",
        pd.DataFrame(
            [
                activity("ok"),
                activity("lost", rawJsonPath="raw/garmin/lost.json"),
                activity("gone", rawJsonPath="raw/garmin/gone.json"),
                activity("shuffled"),
                activity("unflagged", hasTimeseries=False),
            ]
        ),
    )
    store.write_activity_dataset("timeseries", "ok", series())
    store.write_activity_dataset("timeseries", "shuffled", series(6).iloc[[3, 4, 5, 0, 1, 2]])
    store.write_activity_dataset("timeseries", "unflagged", series())
    service = DataIntegrityService(store, config)

    report = service.check()
    assert not report.ok
    assert (report.missing, report.unordered, report.unflagged) == (["gone", "lost"], ["shuffled"], ["unflagged"])

    result = service.repair(recompute=False)
    assert result.unrecoverable == ["gone"]
    after = service.check()
    assert (after.missing, after.unordered, after.unflagged) == (["gone"], [], [])
    assert store.read_activity_dataset("timeseries", "lost")["hr"].tolist() == [140.0, 141.0, 142.0, 143.0]
    pd.testing.assert_series_equal(
        pd.to_datetime(store.read_activity_dataset("timeseries", "shuffled")["timestamp"], format="mixed", utc=True),
        pd.to_datetime(series(6)["timestamp"], format="mixed", utc=True),
        check_dtype=False,
    )


def test_partial_rebuild_gives_the_same_hr_zones_as_a_full_one(store: DuckDBStore, config: Config) -> None:
    """Recomputing some activities fitted their zones on those activities alone."""
    rng = np.random.default_rng(7)
    rows = []
    for i in range(6):
        day = f"2026-05-{1 + i * 4:02d}"
        rows.append(activity(f"r{i}", startTime=f"{day} 10:00:00"))
        ts = series(1500, start=f"{day}T08:00:00")
        ts["hr"] = 120.0 + i * 8 + 20 * np.sin(np.arange(1500) / 60) + rng.normal(0, 2, 1500)
        store.write_activity_dataset("timeseries", f"r{i}", ts)
    store.write_table("activities", pd.DataFrame(rows))

    def borders() -> pd.DataFrame:
        df = store.read_csv("activities_metrics.csv").set_index("activityId").sort_index()
        return df[[c for c in df.columns if c.lower().startswith("hrzone_") or "border" in c.lower()]]

    rebuild_cache_parallel(store, config, max_workers=1)
    full = borders()
    assert full.shape[1] > 0
    rebuild_cache_parallel(store, config, activity_ids=["r4", "r5"], max_workers=1)
    pd.testing.assert_frame_equal(borders(), full, check_dtype=False, rtol=1e-9)
    assert store.activity_dataset_ids("metrics_ts") == {f"r{i}" for i in range(6)}


def test_metrics_exist_for_activities_without_any_csv(store: DuckDBStore, config: Config) -> None:
    """Garmin activities never have a CSV; metrics_ts used to be skipped for all of them."""
    datasets = ActivityDatasets(config, store)
    assert not datasets.exists("timeseries", "a")
    datasets.save("timeseries", "a", series())
    assert not datasets.csv_path("timeseries", "a").exists()
    assert datasets.load("timeseries", "a") is not None


# --- Garmin sync and laps ---------------------------------------------------------


class GarminWithLaps(FakeGarmin):
    def __init__(self, activities: list[dict[str, Any]], laps: int = 2) -> None:
        super().__init__(activities)
        self.laps = laps
        self.split_requests: list[str] = []

    def get_activity_splits(self, activity_id: str) -> dict[str, Any]:
        self.split_requests.append(activity_id)
        lap = {"distance": 1000.0, "duration": 300.0, "movingDuration": 290.0, "averageHR": 150, "averageSpeed": 3.4}
        return {"lapDTOs": [{**lap, "lapIndex": i + 1} for i in range(self.laps)]}


def _sync(store: DuckDBStore, config: Config, client: FakeGarmin) -> GarminImportService:
    service = GarminImportService(storage=store, config=config, client_factory=lambda **_: client)
    service.sync_last_n_days("a1", 14)
    return service


def _garmin_summary(aid: str) -> dict[str, Any]:
    client = FakeGarmin([])
    return client.get_activity(aid)


def test_sync_restores_a_known_activity_that_lost_its_series(store: DuckDBStore, config: Config) -> None:
    client = GarminWithLaps([_garmin_summary("101")])
    _sync(store, config, client)
    assert len(store.read_activity_dataset("timeseries", "101")) == 2
    store.delete_activities("timeseries", ["101"])
    assert store.read_activity_dataset("timeseries", "101").empty

    _sync(store, config, client)
    assert len(store.read_activity_dataset("timeseries", "101")) == 2


def test_sync_imports_laps_and_backfill_asks_only_once(store: DuckDBStore, config: Config) -> None:
    client = GarminWithLaps([_garmin_summary("101")])
    service = _sync(store, config, client)
    laps = store.read_activity_dataset("laps", "101")
    assert laps["lapIndex"].astype(int).tolist() == [1, 2]
    assert laps["distanceKm"].tolist() == [1.0, 1.0]

    table = build_laps_table(laps)
    assert table["Tour"].tolist() == [1, 2]
    assert not (table[["Distance (km)", "Temps", "Allure (min/km)", "FC moy."]] == "—").any().any()

    client.split_requests.clear()
    assert service.backfill_laps("a1", client=client) == []
    assert client.split_requests == []


def test_backfill_fills_old_activities_and_survives_a_refusal(store: DuckDBStore, config: Config) -> None:
    _sync(store, config, FakeGarmin([_garmin_summary("101")]))  # imported before laps were supported
    assert store.read_activity_dataset("laps", "101").empty

    class Refusing(GarminWithLaps):
        def get_activity_splits(self, activity_id: str) -> dict[str, Any]:
            raise ConnectionError("429")

    service = GarminImportService(storage=store, config=config, client_factory=lambda **_: FakeGarmin([]))
    assert service.backfill_laps("a1", client=Refusing([])) == []
    assert service.backfill_laps("a1", client=GarminWithLaps([])) == ["101"]  # a refusal is retried
    assert len(store.read_activity_dataset("laps", "101")) == 2


def test_garmin_samples_follow_metrics_index_not_position() -> None:
    details = {
        "metricDescriptors": [
            {"metricsIndex": 1, "key": "directHeartRate"},
            {"metricsIndex": 0, "key": "directTimestamp"},
        ],
        "activityDetailMetrics": [{"metrics": [1777622400000, 151.0]}],
    }
    assert GarminImportService.build_timeseries_df(details, None)["hr"].tolist() == [151.0]


# --- Duplicates across providers ---------------------------------------------------


@pytest.mark.parametrize(
    ("garmin", "strava"),
    [
        ({"sportType": "BOULDERING", "distanceKm": None}, {"sportType": "RockClimbing", "distanceKm": 0.0}),
        ({"sportType": "RIDE", "elapsedSec": 2674, "movingSec": 2600}, {"sportType": "Ride", "elapsedSec": 3747}),
        ({"sportType": "RESORT_SKIING", "distanceKm": 33.4}, {"sportType": "AlpineSki", "distanceKm": 22.4}),
    ],
    ids=["climbing_labels", "pauses_counted_differently", "lifts_counted_differently"],
)
def test_same_recording_on_both_providers_is_a_duplicate(garmin: dict[str, Any], strava: dict[str, Any]) -> None:
    index = ActivityMatchIndex(pd.DataFrame([activity("g1", **garmin)]))
    incoming = activity("s1", source="strava", startTime="2026-05-01T10:00:03Z", **{"movingSec": None, **strava})
    assert index.find_duplicate(incoming) == "g1"
    later = {**incoming, "startTime": "2026-05-01T10:25:00Z"}
    assert index.find_duplicate(later) is None


def test_strava_cache_rebuild_keeps_user_data_and_adds_no_duplicate(
    store: DuckDBStore, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rebuild recreated 150 merged activities, and erased descriptions, race links and other athletes."""
    monkeypatch.setattr("core.metrics.fast_rebuild.rebuild_cache_parallel", lambda *a, **k: {})
    store.write_table(
        "activities",
        pd.DataFrame(
            [
                activity("g1"),
                activity("s2", source="strava", startTime="2026-05-02T10:00:00Z", name="My title",
                         description="My notes", raceId="race-1", distanceKm=1.0),
                activity("other", athleteId="a2"),
            ]
        ),
    )
    config.raw_strava_dir.mkdir(parents=True)
    raw = {"sport_type": "Run", "distance": 10000.0, "elapsed_time": 3600, "moving_time": 3600, "name": "Strava title"}
    for aid, day in (("1", "01"), ("2", "02"), ("3", "03")):
        detail = {**raw, "id": f"s{aid}", "start_date_local": f"2026-05-{day}T10:00:00Z"}
        (config.raw_strava_dir / f"s{aid}.json").write_text(json.dumps(detail), encoding="utf-8")

    returned = StravaService(store, config).rebuild_from_cache("a1")

    rows = ActivitiesRepo(store).list().set_index("activityId")
    assert sorted(rows.index) == ["g1", "other", "s2", "s3"]  # s1 is g1 seen by Strava
    assert sorted(returned) == ["g1", "s2", "s3"]
    assert rows.loc["s2", ["name", "description", "raceId"]].tolist() == ["My title", "My notes", "race-1"]
    assert rows.loc["s2", "distanceKm"] == 10.0  # refreshed from the raw file


def test_duplicate_merge_keeps_garmin_with_strava_title_notes_and_links(store: DuckDBStore, config: Config) -> None:
    config.raw_strava_dir.mkdir(parents=True)
    (config.raw_strava_dir / "s1.json").write_text(json.dumps({"description": "Great day"}), encoding="utf-8")
    store.write_table(
        "activities",
        pd.DataFrame(
            [
                activity("g1", name="Grenoble Run"),
                activity("s1", source="strava", name="First race", startTime="2026-05-01T10:00:00Z",
                         rawJsonPath="raw/strava/s1.json", polyline="abc"),
                activity("s2", source="strava", name="Alone", startTime="2026-05-03T10:00:00Z"),
            ]
        ),
    )
    store.write_csv(
        "links.csv",
        pd.DataFrame(
            [
                {"linkId": "l1", "plannedSessionId": "p1", "activityId": "s1", "comments": "felt good"},
                {"linkId": "l2", "plannedSessionId": "p2", "activityId": "s2", "comments": ""},
            ]
        ),
    )
    for aid in ("g1", "s1", "s2"):
        store.write_activity_dataset("timeseries", aid, series(30))
    store.compact_dataset_to_parquet("timeseries")
    service = DuplicateMergeService(store, config)

    service.merge(service.find())

    rows = ActivitiesRepo(store).list().set_index("activityId")
    assert sorted(rows.index) == ["g1", "s2"]
    assert rows.loc["g1", ["source", "name", "description", "polyline"]].tolist() == [
        "garmin", "First race", "Great day", "abc",
    ]
    links = store.read_csv("links.csv").set_index("linkId")
    assert links["activityId"].to_dict() == {"l1": "g1", "l2": "s2"}
    assert links.loc["l1", "comments"] == "felt good"
    assert store.activity_dataset_ids("timeseries") == {"g1", "s2"}
    assert sorted(store.read_csv("activities_metrics.csv")["activityId"].astype(str)) == ["g1", "s2"]
    assert service.find() == []
    state = store.read_csv("activity_metadata_state.csv").set_index("activityId").loc["g1"]
    assert str(state["localNameEdited"]).lower() == "true"  # a Garmin sync must not restore "Grenoble Run"
