"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import pandas as pd

from utils.series_filters import filter_series_outliers


def test_filter_series_outliers_time_reference() -> None:
    timestamps = pd.date_range("2025-01-01", periods=9, freq="1s")
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "elevationM": [100, 101, 102, 500, 103, 104, 105, 106, 107],
        }
    )

    filtered = filter_series_outliers(df, value_col="elevationM", reference_col="timestamp", window=5.0, sigma=3.0)

    assert filtered.loc[3, "elevationM"] != 500
    assert abs(filtered.loc[3, "elevationM"] - 102.5) < 0.01
