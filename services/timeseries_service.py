"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from services.activity_datasets import ActivityDatasets
from utils.config import Config


@dataclass
class TimeseriesService:
    config: Config
    storage: Optional[Any] = None

    def load(self, activity_id: str) -> Optional[pd.DataFrame]:
        """Return the activity timeseries DataFrame (Parquet/DuckDB first, CSV fallback)."""
        return ActivityDatasets(self.config, self.storage).load("timeseries", activity_id)

    def load_metrics_ts(self, activity_id: str) -> Optional[pd.DataFrame]:
        """Return the cached metrics timeseries DataFrame (Parquet/DuckDB first, CSV fallback)."""
        return ActivityDatasets(self.config, self.storage).load("metrics_ts", activity_id)

    def has_elevation_metrics(self, activity_id: str) -> bool:
        """Check if cached elevation metrics are available for an activity.
        
        Returns True if metrics_ts file exists and contains the required
        elevation profile columns (cumulated_distance, elevationM_ma_5, grade_ma_10).
        """
        df = self.load_metrics_ts(activity_id)
        if df is None:
            return False
        
        required_cols = ["cumulated_distance", "elevationM_ma_5", "grade_ma_10"]
        return all(col in df.columns for col in required_cols)
