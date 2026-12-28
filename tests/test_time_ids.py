"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

import datetime as dt

from utils.time import iso_week_end, iso_week_start


def test_week_boundaries():
    d = dt.date(2025, 10, 6)  # Monday
    start = iso_week_start(d)
    end = iso_week_end(d)
    assert start.weekday() == 0
    assert end.weekday() == 6
