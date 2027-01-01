"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Single access point to per-activity datasets (timeseries, metrics_ts, laps, speed_profil).

Services must go through this class instead of building `<dir>/<activityId>.csv` paths. With DuckDBStore the
data lives in DuckDB/Parquet and no CSV is written, so a CSV path check wrongly reports "no data".
`tests/test_static_guards.py` enforces this.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

LOGGER = logging.getLogger(__name__)

_CONFIG_DIR_ATTRS = {
    "timeseries": "timeseries_dir",
    "metrics_ts": "metrics_ts_dir",
    "laps": "laps_dir",
    "speed_profil": "speed_profile_dir",
}


# Computed once from the series by the climbs and similar-activities modules, then only when missing
SERIES_CACHES = ("climbs", "route_fingerprints")


def forget_series_caches(store: Any, activity_ids: Sequence[str]) -> None:
    """Call after replacing series, so that climbs and route fingerprints are computed again on demand."""
    for dataset in SERIES_CACHES:
        store.delete_activities(dataset, activity_ids)


@dataclass
class ActivityDatasets:
    """Read and write one activity's rows in DuckDB/Parquet, or in CSV files with the legacy storage."""

    config: Any
    storage: Optional[Any] = None

    @property
    def uses_store(self) -> bool:
        return self.storage is not None and hasattr(self.storage, "read_activity_dataset")

    def csv_path(self, dataset: str, activity_id: str) -> Path:
        return Path(getattr(self.config, _CONFIG_DIR_ATTRS[dataset])) / f"{activity_id}.csv"

    def load(self, dataset: str, activity_id: str) -> Optional[pd.DataFrame]:
        """Return the activity's rows, or None when there are none."""
        if self.uses_store:
            try:
                df = self.storage.read_activity_dataset(dataset, str(activity_id))  # type: ignore[union-attr]
                if df is not None and not df.empty:
                    return df
            except Exception:
                LOGGER.exception("Could not read %s for activity %s from the store", dataset, activity_id)
        path = self.csv_path(dataset, activity_id)
        if not path.exists() or path.stat().st_size == 0:
            return None
        try:
            df = pd.read_csv(path)
        except Exception:
            LOGGER.warning("Unreadable %s file for activity %s", dataset, activity_id, exc_info=True)
            return None
        return None if df.empty else df

    def exists(self, dataset: str, activity_id: str) -> bool:
        return self.load(dataset, activity_id) is not None

    def save(self, dataset: str, activity_id: str, df: pd.DataFrame) -> Path:
        """Replace the activity's rows and return the file that holds the dataset."""
        if self.uses_store:
            self.storage.write_activity_dataset(dataset, str(activity_id), df)  # type: ignore[union-attr]
            return self.storage.parquet_path(dataset)  # type: ignore[union-attr]
        path = self.csv_path(dataset, activity_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return path
