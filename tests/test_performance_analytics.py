"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Unit tests for reusable performance analytics helpers in
services/performance_analytics.py.
"""

from __future__ import annotations

import pandas as pd
import pytest

from services.performance_analytics import (
    attach_previous_daily_features,
    compute_ctl_atl_tsb,
    compute_redi_load_features,
    ctl_readiness_factor,
    ewma_from_tau,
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

    activities = pd.DataFrame({"activityId": ["a1", "a2"], "startDate": ["2025-05-01", "2025-05-05"]})
    merged = attach_previous_daily_features(activities, pmc, feature_cols=["ctl", "atl", "tsb"])
    assert pd.isna(merged.loc[0, "ctl"])
    assert merged.loc[1, "ctl"] == pytest.approx(pmc.loc[3, "ctl"])
