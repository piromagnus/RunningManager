"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

import pytest


def test_estimate_km_uses_fundamental_threshold(planner):
    km = planner.estimate_km("ath-1", duration_sec=2700)
    assert km == pytest.approx((2700 / 3600) * 10.0, rel=1e-3)


def test_interval_duration_supports_loops_structure(planner, interval_steps_loops):
    assert planner.estimate_interval_duration_sec(interval_steps_loops) == 300 + 180 + (2 * (120 + 60))


def test_between_loop_recovery_between_distinct_loops(planner):
    steps = {
        "warmupSec": 0,
        "cooldownSec": 0,
        "betweenLoopRecoverSec": 30,
        "preBlocks": [],
        "postBlocks": [],
        "loops": [
            {
                "repeats": 1,
                "actions": [{"kind": "run", "sec": 60, "targetType": "hr", "targetLabel": "Threshold 30"}],
            },
            {
                "repeats": 1,
                "actions": [{"kind": "run", "sec": 90, "targetType": "hr", "targetLabel": "Threshold 60"}],
            },
        ],
    }
    duration = planner.estimate_interval_duration_sec(steps)
    # 60 + between 30 + 90
    assert duration == 60 + 30 + 90
