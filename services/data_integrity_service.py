"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Detects and repairs activities whose timeseries is missing or out of order.

Repairs use local files only (original Garmin files, raw Garmin JSON, legacy CSV), then recompute the
derived datasets.

    python -m services.data_integrity_service            # report, exit code 1 when something is wrong
    python -m services.data_integrity_service --repair   # fix what can be fixed (stop the app first)
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from persistence.repositories import ActivitiesRepo
from services.activity_datasets import forget_series_caches
from services.garmin_import_api import GarminImportService
from services.garmin_original_files import GarminOriginalFiles, read_series

LOGGER = logging.getLogger(__name__)


@dataclass
class IntegrityReport:
    """Activity IDs affected by each problem."""

    activities: int = 0
    missing: List[str] = field(default_factory=list)  # flagged hasTimeseries, but no rows stored
    unordered: List[str] = field(default_factory=list)  # timestamps go backwards
    unflagged: List[str] = field(default_factory=list)  # rows stored, but hasTimeseries is false

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unordered or self.unflagged)


@dataclass
class RepairResult:
    restored: List[str] = field(default_factory=list)
    reordered: List[str] = field(default_factory=list)
    reflagged: List[str] = field(default_factory=list)
    unrecoverable: List[str] = field(default_factory=list)


def _is_true(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "1.0", "yes"}


class DataIntegrityService:
    """Compare the activities table with the timeseries dataset, and repair the differences."""

    def __init__(self, store: Any, config: Any):
        self.store = store
        self.config = config
        self.activities = ActivitiesRepo(store)

    def check(self) -> IntegrityReport:
        acts = self.activities.list()
        report = IntegrityReport(activities=len(acts))
        if acts.empty:
            return report
        stored = self.store.activity_dataset_ids("timeseries")
        known = acts["activityId"].astype(str)
        flagged = acts["hasTimeseries"].map(_is_true)
        report.missing = sorted(known[flagged & ~known.isin(stored)])
        report.unflagged = sorted(known[~flagged & known.isin(stored)])
        report.unordered = self._unordered_ids()
        return report

    def _unordered_ids(self) -> List[str]:
        """Return activities with at least one timestamp earlier than the row before it."""
        query = """
            SELECT DISTINCT activityId FROM (
                SELECT activityId, t, lag(t) OVER (PARTITION BY activityId ORDER BY n) AS previous
                FROM (SELECT activityId, {row} AS n, TRY_CAST("timestamp" AS TIMESTAMPTZ) AS t FROM {relation})
            ) WHERE t < previous
        """
        ids: set[str] = set()
        delta = self.store._delta_table_name("timeseries")
        pending: set[str] = set()
        if self.store.table_exists(delta) and "timestamp" in self.store.table_columns(delta):
            pending = set(
                self.store.query_df(f'SELECT DISTINCT activityId FROM "{delta}"')["activityId"].astype(str)
            )
            found = self.store.query_df(query.format(row="rowid", relation=f'"{delta}"'))
            ids |= set(found["activityId"].astype(str))
        pq_file = self.store.parquet_path("timeseries")
        if pq_file.exists():
            found = self.store.query_df(
                query.format(row="file_row_number", relation="read_parquet(?, file_row_number=true)"),
                [str(pq_file)],
            )
            ids |= set(found["activityId"].astype(str)) - pending
        return sorted(ids)

    def repair(self, *, recompute: bool = True) -> RepairResult:
        """Restore missing series, reorder shuffled ones, then refresh flags and derived datasets."""
        report = self.check()
        result = RepairResult()
        rows = self.activities.list()
        rows = rows.assign(activityId=rows["activityId"].astype(str)).set_index("activityId", drop=False)
        frames: List[pd.DataFrame] = []

        for aid in report.missing:
            df = self._load_from_local_files(aid, rows.loc[aid].get("rawJsonPath"))
            if df is None:
                result.unrecoverable.append(aid)
                continue
            frames.append(df.assign(activityId=aid))
            result.restored.append(aid)
        for aid in report.unordered:
            df = self.store.read_activity_dataset("timeseries", aid)
            stamps = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed", utc=True)
            order = stamps.sort_values(kind="stable", na_position="last").index
            frames.append(df.loc[order].reset_index(drop=True).assign(activityId=aid))
            result.reordered.append(aid)
        if frames:
            self.store.write_activity_dataset_batch("timeseries", pd.concat(frames, ignore_index=True))
            forget_series_caches(self.store, [*result.restored, *result.reordered])

        for aid in report.unflagged:
            self.activities.update(aid, {"hasTimeseries": True})
            result.reflagged.append(aid)

        touched = [*result.restored, *result.reordered, *result.reflagged]
        # Race comparisons are cached per activity and were computed from the old rows
        for aid in touched:
            for cached in (self.store.base_dir / "race_pacing").glob(f"*_{aid}_comparison.csv"):
                cached.unlink(missing_ok=True)
        if recompute:
            if touched or self.ids_without_metrics():
                from core.metrics.fast_rebuild import rebuild_cache_parallel

                # Every activity, because HR zones are fitted on a window that spans several of them.
                # Passing IDs merges the results instead of replacing whole datasets.
                known = self.activities.list()["activityId"].astype(str).tolist()
                rebuild_cache_parallel(self.store, self.config, activity_ids=known)
        return result

    def ids_without_metrics(self) -> List[str]:
        """Return known activities that have a timeseries but no derived metrics_ts rows.

        Activities without usable GPS and heart rate never get metrics, so this is not an error by itself.
        """
        acts = self.activities.list()
        if acts.empty:
            return []
        stored = self.store.activity_dataset_ids("timeseries")
        return sorted((set(acts["activityId"].astype(str)) & stored) - self.store.activity_dataset_ids("metrics_ts"))

    def _load_from_local_files(self, activity_id: str, raw_path: Any) -> Optional[pd.DataFrame]:
        csv_path = Path(self.config.data_dir) / "timeseries" / f"{activity_id}.csv"
        if csv_path.exists() and csv_path.stat().st_size > 0:
            df = pd.read_csv(csv_path)
            if not df.empty:
                return df
        original = GarminOriginalFiles(self.store, self.config).path(activity_id)
        if original.exists():
            df = read_series(original)
            if not df.empty:
                return df
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        path = Path(raw_path)
        path = path if path.is_absolute() else Path(self.config.data_dir) / path
        if not path.exists():
            return None
        try:
            detail: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            LOGGER.warning("Unreadable raw activity file %s", path, exc_info=True)
            return None
        provider = detail.get("garminActivityDetails")
        if not isinstance(provider, dict):
            return None
        df = GarminImportService.build_timeseries_df(provider, detail.get("start_date"))
        return None if df.empty else df


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check and repair activity timeseries.")
    parser.add_argument("--repair", action="store_true", help="fix what can be fixed from local files")
    args = parser.parse_args(argv)

    from core.api import create_core_api

    api = create_core_api()
    try:
        service = DataIntegrityService(api.store, api.config)
        report = service.check()
        print(
            f"{report.activities} activities: {len(report.missing)} missing, "
            f"{len(report.unordered)} out of order, {len(report.unflagged)} unflagged timeseries"
        )
        if not args.repair:
            return 0 if report.ok else 1
        result = service.repair()
        after = service.check()
        print(
            f"Restored {len(result.restored)}, reordered {len(result.reordered)}, "
            f"reflagged {len(result.reflagged)}, unrecoverable {len(result.unrecoverable)}"
        )
        print(f"After repair: {len(after.missing)} missing, {len(after.unordered)} out of order")
        return 0 if after.ok else 1
    finally:
        api.close()


if __name__ == "__main__":
    raise SystemExit(main())
