"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Road cycling energy balance. All inputs in SI units, no device power.
"""

from collections.abc import Callable, Iterator
from dataclasses import astuple, dataclass

import numpy as np
import pandas as pd

from modules.climbs.segmentation import _compute_step_distances_m, smooth_elevation

G = 9.80665
MINUTES = (1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60, 90, 120, 180)


@dataclass(frozen=True)
class Bike:
    rider: float
    equipment: float = 10.0
    crr: float = 0.005
    cda: float = 0.32
    wind: float = 0.0
    efficiency: float = 0.97
    density: float = 1.225

    def __post_init__(self):
        if (
            not np.isfinite(astuple(self)).all()
            or self.rider <= 0
            or self.equipment < 0
            or min(self.crr, self.cda) < 0
            or not 0 < self.efficiency <= 1
            or self.density <= 0
        ):
            raise ValueError("Invalid cycling parameters")


def outdoor(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return rows
    raw = (
        rows.get("sportType", rows.sport)
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z]", "", regex=True)
    )
    return rows[
        (rows.sport == "RIDE")
        & (rows.segmentType == "climb")
        & ~raw.str.contains("virtual|indoor|ebike|electric|assist|trainer")
    ]


def climb_blocks(
    trace: pd.DataFrame, climbs: pd.DataFrame
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Reuse segmentation distances and split before smoothing at time gaps."""
    climbs = outdoor(climbs)
    if climbs.empty or trace.empty or not {"timestamp", "elevationM"}.issubset(trace):
        return
    df = trace.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce", format="mixed")
    df = df.sort_values("timestamp").dropna(subset=["timestamp"])
    if len(df) < 2:
        return
    time = (df.timestamp - df.timestamp.iloc[0]).dt.total_seconds().to_numpy()
    dt = np.diff(time, prepend=0.0).clip(0, 300)
    dt[1:][dt[1:] == 0] = np.median(dt[dt > 0]) if dt.any() else 1
    distance = np.cumsum(_compute_step_distances_m(df, dt))
    if not np.isfinite(distance[-1]) or distance[-1] <= 0:
        return
    altitude = pd.to_numeric(df.elevationM, errors="coerce").to_numpy(dtype=float)
    indices = np.flatnonzero(np.isfinite(altitude))
    if len(indices) < 2:
        return
    valid_time = time[indices]
    gaps = np.diff(valid_time)
    # Detect altitude steps even when a GPS fix is repeated for several seconds.
    previous = indices[np.searchsorted(valid_time, valid_time - 5)]
    jump = np.abs(altitude[indices] - altitude[previous])
    suspect = jump > 4 + 0.45 * (distance[indices] - distance[previous])
    split = (gaps > 30) | (gaps <= 0) | suspect[1:] | suspect[:-1]
    for block in np.split(indices, np.flatnonzero(split) + 1):
        if len(block) < 2:
            continue
        t = time[block]
        h = smooth_elevation(df.iloc[block], np.diff(t, prepend=t[0]), "RIDE")
        d = distance[block]
        for row in climbs.itertuples():
            i = np.searchsorted(d, row.startKm * 1000)
            j = np.searchsorted(d, row.endKm * 1000, side="right")
            if j - i >= 2 and d[j - 1] > d[i]:
                yield row.segmentId, t[i:j], h[i:j], d[i:j]


def energy(t, h, d, bike, *, mass=None, wind=None, crr=None, cda=None, scale=1.0, height_error=0.0):
    """Cumulative net crank work in J. Columns can represent Monte Carlo draws."""
    mass = bike.rider + bike.equipment if mass is None else mass
    wind = bike.wind if wind is None else wind
    crr = bike.crr if crr is None else crr
    cda = bike.cda if cda is None else cda
    # Distance along the map approximates horizontal distance. Smooth speed over 8 s.
    lo = np.maximum(t[0], t - 4)
    hi = np.minimum(t[-1], t + 4)
    v = ((np.interp(hi, t, d) - np.interp(lo, t, d)) / (hi - lo))[:, None] * scale
    speed = (v[1:] + v[:-1]) / 2
    air = speed + wind
    density = bike.density * np.exp(-(h[1:] + h[:-1])[:, None] / 17000)
    drag = 0.5 * density * cda * air * np.abs(air) * np.diff(d)[:, None] * scale
    work = mass * (
        G * ((h - h[0])[:, None] + height_error + crr * (d - d[0])[:, None] * scale)
        + 0.5 * (v * v - v[0] * v[0])
    )
    work[1:] += np.cumsum(drag, axis=0)
    return work / bike.efficiency


def window_starts(t, duration):
    return np.union1d(t[t <= t[-1] - duration], t[t >= t[0] + duration] - duration)


def windows(t, h, d):
    for minutes in MINUTES:
        duration = minutes * 60
        if t[-1] - t[0] < duration:
            break
        starts = window_starts(t, duration)
        gain = np.interp(starts + duration, t, h) - np.interp(starts, t, h)
        distance = np.interp(starts + duration, t, d) - np.interp(starts, t, d)
        valid = (gain > 0) & (distance > 0)
        if valid.any():
            yield minutes, starts[valid], gain[valid]


def calculate(ranking: pd.DataFrame, load: Callable[[str], pd.DataFrame], bike: Bike):
    """Full climbs require uninterrupted coverage. Records may use a continuous sub-block."""
    efforts = []
    totals = []
    if ranking.empty:
        return ranking.copy(), pd.DataFrame()
    for aid, group in outdoor(ranking).groupby("activityId"):
        for seg, t, h, d in climb_blocks(load(aid), group):
            work = energy(t, h, d, bike)[:, 0]
            key = dict(activityId=aid, segmentId=seg)
            watts = (work[-1] - work[0]) / (t[-1] - t[0])
            totals.append(dict(**key, bikeW=watts, first=d[0], last=d[-1]))
            for minutes, starts, gain in windows(t, h, d):
                duration = minutes * 60
                power = (
                    np.interp(starts + duration, t, work) - np.interp(starts, t, work)
                ) / duration
                i = int(np.argmax(power))
                if power[i] > 0:
                    efforts.append(
                        dict(
                            **key,
                            minutes=minutes,
                            bikeW=power[i],
                            bikeWkg=power[i] / bike.rider,
                            riseM=gain[i],
                            offsetSec=starts[i],
                        )
                    )
    keys = ["activityId", "segmentId"]
    result = ranking.drop(columns=["bikeW", "bikeWkg", "wKgEst"], errors="ignore").copy()
    if totals:
        whole = pd.DataFrame(totals)
        whole = whole[~whole.duplicated(keys, keep=False)]
        result = result.merge(whole, on=keys, how="left")
        covered = ((result["first"] - result.startKm * 1000).abs() <= 25) & (
            (result["last"] - result.endKm * 1000).abs() <= 25
        )
        result["bikeW"] = result.bikeW.where(covered & (result.bikeW > 0))
        result = result.drop(columns=["first", "last"])
    else:
        result["bikeW"] = np.nan
    result["bikeWkg"] = result.bikeW / bike.rider
    if not efforts:
        return result, pd.DataFrame()
    frame = pd.DataFrame(efforts)
    winners = frame.loc[frame.groupby("minutes").bikeW.idxmax()]
    return result, winners.merge(ranking, on=keys, suffixes=("", "_segment"))
