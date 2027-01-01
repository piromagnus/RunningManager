"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Read-only outdoor cycling audit. Only use timestamps, location, speed and elevation.
"""

import os

import duckdb
import pandas as pd

from core.sports import normalize_sport_type
from modules.climbs.power import Bike, calculate
from modules.climbs.segmentation import segment_climbs_and_descents
from modules.climbs.uncertainty import Scenario, simulate_profile


def main():
    db = duckdb.connect(os.getenv("AUDIT_DB", "data/running_manager.duckdb"), read_only=True)
    activities = db.sql("select activityId, sportType, athleteId from activities").df()
    if activities.athleteId.nunique() != 1:
        raise ValueError("Audit requires one athlete")
    types = activities.set_index("activityId").sportType
    ids = types[types.map(normalize_sport_type) == "RIDE"].index.tolist()
    if not db.sql(
        "select count(*) from information_schema.tables where table_name='_delta_timeseries'"
    ).fetchall()[0][0]:
        db.execute("""create temp view _delta_timeseries as select * from
                    'data/parquet/timeseries.parquet' limit 0""")
    df = db.execute(
        """with streams as (
        select activityId,try_cast(timestamp as timestamptz) as timestamp,elevationM,lat,lon,paceKmh
        from _delta_timeseries union all
        select activityId,timestamp,elevationM,lat,lon,paceKmh from 'data/parquet/timeseries.parquet'
        anti join (select distinct activityId from _delta_timeseries) using(activityId))
        select * from streams where activityId in (select unnest(?))""",
        [ids],
    ).df()
    traces = dict(tuple(df.groupby("activityId")))
    segments = [
        segment_climbs_and_descents(g, sport="RIDE", activity_id=k) for k, g in traces.items()
    ]
    rows = pd.concat([s for s in segments if len(s)], ignore_index=True)
    rows = rows[rows.segmentType == "climb"].copy()
    rows["sportType"] = rows.activityId.map(types)
    bike = Bike(float(os.getenv("RIDER_KG", "70")))
    full, records = calculate(rows, traces.get, bike)
    print(bike, len(traces), "rides", len(full), "climbs", full.bikeW.count(), "complete")
    print(
        records[["minutes", "bikeW", "bikeWkg", "riseM", "isAnomaly"]]
        .round(2)
        .to_string(index=False),
        flush=True,
    )
    sims = simulate_profile(rows, traces.get, bike, Scenario())
    print(sims[["minutes", "lowW", "highW"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
