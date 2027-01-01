"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Original Garmin FIT files: laps, full-resolution series, download, repair, and the Personal API sync.
"""

from __future__ import annotations

import datetime as dt
import io
import struct
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fitparse.records import Crc

from core.config import Config
from core.storage.duckdb_store import DuckDBStore
from services.data_integrity_service import DataIntegrityService
from services.garmin_import_api import GarminImportService
from services.garmin_original_files import GarminOriginalFiles, is_more_complete, read_laps, read_series
from services.garmin_personal_api import GarminPersonalApiClient, GarminPersonalImportService
from tests.test_garmin_personal_api import _RoutingSession
from tests.test_storage_integrity import activity, make_config, series

FIT_EPOCH_OFFSET = 631065600
START = int(pd.Timestamp("2026-05-01T08:00:00Z").timestamp()) - FIT_EPOCH_OFFSET
UINT8, UINT16, UINT32 = 0x02, 0x84, 0x86
RECORD = [(253, 4, UINT32), (3, 1, UINT8), (6, 2, UINT16)]  # timestamp, heart_rate, speed in mm/s
LAP = [(2, 4, UINT32), (7, 4, UINT32), (8, 4, UINT32), (9, 4, UINT32), (15, 1, UINT8)]


def make_fit(points: int, laps: int) -> bytes:
    """Build a small valid FIT file, one point per second."""

    def definition(local: int, message: int, fields: list[tuple[int, int, int]]) -> bytes:
        return struct.pack("<BBBHB", 0x40 | local, 0, 0, message, len(fields)) + b"".join(bytes(f) for f in fields)

    body = definition(0, 20, RECORD)
    body += b"".join(struct.pack("<BIBH", 0, START + i, 140 + i % 5, 3000) for i in range(points))
    body += definition(1, 19, LAP)
    for i in range(laps):
        body += struct.pack("<BIIIIB", 1, START + i * 300, 310_000, 300_000, 100_000, 150 + i)
    header = struct.pack("<BBHI4s", 14, 0x10, 2100, len(body), b".FIT")
    header += struct.pack("<H", Crc.calculate(header))
    return header + body + struct.pack("<H", Crc.calculate(header + body))


def zipped(name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, data)
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path: Path):
    s = DuckDBStore(tmp_path)
    yield s
    s.close()


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return make_config(tmp_path)


def test_laps_are_read_from_a_nested_archive() -> None:
    laps = read_laps(zipped("outer.zip", zipped("1_ACTIVITY.fit", make_fit(10, laps=2))))
    assert [lap["lap_index"] for lap in laps] == [1, 2]
    assert laps[0]["distance"] == 1000.0
    assert (laps[0]["elapsed_time"], laps[0]["moving_time"]) == (310.0, 300.0)
    assert laps[1]["average_heartrate"] == 151.0
    assert read_laps(b"not a fit file") == []


def test_replacing_series_never_loses_data(store: DuckDBStore, config: Config) -> None:
    files = GarminOriginalFiles(store, config)
    files.save("sparse", zipped("a.fit", make_fit(60, 1)))
    files.save("full", zipped("a.fit", make_fit(20, 1)))
    hr_only = series(30)[["timestamp", "hr", "paceKmh"]]
    store.write_activity_dataset("timeseries", "sparse", hr_only)
    store.write_activity_dataset("timeseries", "full", hr_only)

    for dataset in ("climbs", "route_fingerprints"):
        for aid in ("sparse", "full"):
            store.write_activity_dataset(dataset, aid, pd.DataFrame({"value": [1]}))

    result = files.replace_series(["sparse", "full", "absent"], max_workers=1)

    # Climbs computed on the old series must not be shown any more
    assert store.activity_dataset_ids("climbs") == store.activity_dataset_ids("route_fingerprints") == {"full"}

    assert (result.replaced, result.kept, result.without_file) == (["sparse"], ["full"], ["absent"])
    assert len(store.read_activity_dataset("timeseries", "sparse")) == 60
    assert len(store.read_activity_dataset("timeseries", "full")) == 30
    # More points, but the GPS track would disappear
    assert not is_more_complete(read_series(files.path("sparse")), series(30))


def test_download_resumes_and_reports_errors(store: DuckDBStore, config: Config) -> None:
    class Client:
        asked: list[str] = []

        def download_activity(self, activity_id: int | str) -> bytes:
            self.asked.append(str(activity_id))
            if activity_id == "b":
                raise ConnectionError("429")
            return b"data"

    files = GarminOriginalFiles(store, config)
    client = Client()
    assert list(files.download(client, ["a", "b"], min_interval=0)) == ["b"]
    client.asked.clear()
    files.download(client, ["a", "b"], min_interval=0)
    assert client.asked == ["b"]


def test_repair_uses_the_original_file(store: DuckDBStore, config: Config) -> None:
    store.write_table("activities", pd.DataFrame([activity("7")]))
    GarminOriginalFiles(store, config).save("7", zipped("a.fit", make_fit(50, 1)))
    service = DataIntegrityService(store, config)
    assert service.check().missing == ["7"]
    assert service.repair(recompute=False).restored == ["7"]
    assert len(store.read_activity_dataset("timeseries", "7")) == 50


def test_personal_api_sync_stores_laps_and_classic_sync_keeps_them(
    store: DuckDBStore, config: Config
) -> None:
    router = _RoutingSession()
    router.gpx_zip = zipped("a.fit", make_fit(120, laps=3))

    def client_factory(api_key: str, **kwargs: Any) -> GarminPersonalApiClient:
        return GarminPersonalApiClient(api_key, **{**kwargs, "session": router, "sleep_fn": lambda _s: None})

    service = GarminPersonalImportService(store, config, client_factory=client_factory)
    service.connect("gp_laps_secret_12345", domain="garmin.com")
    summary = service.sync_all(
        "a1",
        days=3,
        include_health_ranges=False,
        include_daily_details=False,
        end_date=dt.date(2026, 10, 20),
    )

    imported = summary["activities"]["imported_ids"]
    assert imported
    for activity_id in imported:
        assert store.read_activity_dataset("laps", activity_id)["distanceKm"].tolist() == [1.0, 1.0, 1.0]
        assert len(store.read_activity_dataset("timeseries", activity_id)) == 120
    assert DataIntegrityService(store, config).check().ok
    classic = GarminImportService(storage=store, config=config)
    assert classic.backfill_laps("a1", client=object()) == []  # nothing left to ask the classic API
