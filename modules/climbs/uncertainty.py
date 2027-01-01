"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Conditional cycling scenarios with per-ride wind and correlated altitude error.
"""

from dataclasses import astuple, dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

from modules.climbs.power import climb_blocks, energy, outdoor, windows


@dataclass(frozen=True)
class Scenario:
    altitude_m: float = 2.0
    wind_ms: float = 1.0
    mass_kg: float = 0.5
    draws: int = 1024
    correlation_s: float = 60.0
    drift_m_h: float = 3.0
    crr_relative: float = 0.20
    cda_relative: float = 0.10
    distance_relative: float = 0.01

    def __post_init__(self):
        if (
            not np.isfinite(astuple(self)).all()
            or min(astuple(self)) < 0
            or self.correlation_s <= 0
            or self.draws < 2
        ):
            raise ValueError("Invalid uncertainty parameters")


def altitude_noise(time, scenario, rng, count):
    rho = np.exp(-np.diff(time) / scenario.correlation_s)
    rhs = rng.normal(0, scenario.altitude_m, (len(time), count))
    rhs[1:] *= np.sqrt(1 - rho**2)[:, None]
    return solve_banded(
        (1, 0), np.vstack([np.ones(len(time)), np.r_[-rho, 0.0]]), rhs, check_finite=False
    )


def interpolate(t, x, values):
    right = np.searchsorted(t, x).clip(1, len(t) - 1)
    left = right - 1
    weight = ((x - t[left]) / (t[right] - t[left]))[:, None]
    return (1 - weight) * values[left] + weight * values[right]


def simulate_profile(ranking, load, bike, scenario, seed=20270101):
    rng = np.random.default_rng(seed)
    n = scenario.draws

    def factor(relative):
        s = np.sqrt(np.log1p(relative**2))
        return rng.lognormal(-s * s / 2, s, n)

    rider = bike.rider * factor(scenario.mass_kg / bike.rider)
    cda = bike.cda * factor(scenario.cda_relative)
    peaks = {}
    for aid, group in outdoor(ranking).groupby("activityId"):
        wind = rng.normal(bike.wind, scenario.wind_ms, n)
        drift = rng.normal(0, scenario.drift_m_h, n)
        scale = factor(scenario.distance_relative)
        crr = bike.crr * factor(scenario.crr_relative)
        for seg, t, h, d in climb_blocks(load(aid), group):
            candidates = list(windows(t, h, d))
            if not candidates:
                continue
            batch = max(1, min(128, 500000 // len(t)))
            for i in range(0, n, batch):
                sl = slice(i, i + batch)
                noise = altitude_noise(t, scenario, rng, len(rider[sl]))
                noise += (t - t[0])[:, None] * drift[sl] / 3600
                work = energy(
                    t,
                    h,
                    d,
                    bike,
                    mass=rider[sl] + bike.equipment,
                    wind=wind[sl],
                    crr=crr[sl],
                    cda=cda[sl],
                    scale=scale[sl],
                    height_error=noise,
                )
                for minutes, x, _ in candidates:
                    duration = minutes * 60
                    values = (interpolate(t, x + duration, work) - interpolate(t, x, work)).max(
                        axis=0
                    ) / duration
                    if minutes not in peaks:
                        peaks[minutes] = (
                            np.full(n, -np.inf),
                            np.empty(n, object),
                            np.zeros(n, int),
                        )
                    best, ids, segments = peaks[minutes]
                    wins = values > best[sl]
                    best[sl][wins] = values[wins]
                    ids[sl][wins] = aid
                    segments[sl][wins] = seg
    rows = []
    for m, (values, ids, segments) in peaks.items():
        low, high = np.quantile(values / rider, [0.025, 0.975])
        low_w, high_w = np.quantile(values, [0.025, 0.975])
        rows.append(
            dict(
                minutes=m,
                lowerBound=low,
                upperBound=high,
                lowW=low_w,
                highW=high_w,
                winningIds=ids,
                winningSegments=segments,
            )
        )
    return pd.DataFrame(rows)
