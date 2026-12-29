"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Fast DuckDB-accelerated activity feed and filtering service (< 15 ms on 561+ activities).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Set

import pandas as pd

from core.sports import normalize_sport_list, normalize_sport_type, sort_sport_codes
from core.storage.duckdb_store import DuckDBStore
from core.time import parse_timestamps_series


@dataclass(frozen=True)
class FastActivityItem:
    """Lightweight activity summary row for the feed and filters."""

    activity_id: str
    athlete_id: str
    name: str
    sport_type: str
    start_time: Optional[pd.Timestamp]
    distance_km: float
    ascent_m: float
    elapsed_sec: float
    moving_sec: float
    avg_hr: Optional[float]
    trimp: Optional[float]
    distance_eq_km: Optional[float]
    has_timeseries: bool
    linked_session_id: Optional[str] = None
    rpe: Optional[float] = None

    @property
    def duration_sec(self) -> float:
        return self.moving_sec if self.moving_sec > 0 else self.elapsed_sec


class FastActivityFeedService:
    """SQL-backed activity feed replacing row-by-row CSV/timestamp parsing."""

    def __init__(self, store: DuckDBStore) -> None:
        self.store = store

    def get_feed_df(self, athlete_id: str, *, limit: int = 0) -> pd.DataFrame:
        """Return joined activities + metrics + links sorted descending by UTC start time."""
        if not self.store.table_exists("activities"):
            return pd.DataFrame()

        has_metrics = self.store.table_exists("activities_metrics")
        has_links = self.store.table_exists("links")

        # Ensure startTimeUtc exists for pure C++ timestamp sorting
        cols = self.store.table_columns("activities")
        order_expr = "a.startTimeUtc DESC NULLS LAST" if "startTimeUtc" in cols else "a.startTime DESC NULLS LAST"

        select_parts = [
            "CAST(a.activityId AS VARCHAR) AS activityId",
            "CAST(a.athleteId AS VARCHAR) AS athleteId",
            "COALESCE(CAST(a.name AS VARCHAR), '') AS name",
            "UPPER(COALESCE(CAST(a.sportType AS VARCHAR), '')) AS sportType",
            "a.startTime AS startTime",
            "a.startTimeUtc AS startTimeUtc" if "startTimeUtc" in cols else "NULL AS startTimeUtc",
            "TRY_CAST(a.distanceKm AS DOUBLE) AS distanceKm",
            "TRY_CAST(a.ascentM AS DOUBLE) AS ascentM",
            "TRY_CAST(a.elapsedSec AS DOUBLE) AS elapsedSec",
            "TRY_CAST(a.movingSec AS DOUBLE) AS movingSec",
            "TRY_CAST(a.avgHr AS DOUBLE) AS avgHr",
            "COALESCE(TRY_CAST(a.hasTimeseries AS BOOLEAN), FALSE) AS hasTimeseries",
        ]
        joins: list[str] = []

        if has_metrics:
            select_parts.extend(
                [
                    "TRY_CAST(m.trimp AS DOUBLE) AS trimp",
                    "TRY_CAST(m.distanceEqKm AS DOUBLE) AS distanceEqKm",
                ]
            )
            joins.append(
                "LEFT JOIN activities_metrics m ON CAST(a.activityId AS VARCHAR) = CAST(m.activityId AS VARCHAR)"
            )
        else:
            select_parts.extend(["NULL::DOUBLE AS trimp", "NULL::DOUBLE AS distanceEqKm"])

        if has_links:
            link_cols = self.store.table_columns("links")
            rpe_expr = (
                'TRY_CAST(l."rpe(1-10)" AS DOUBLE) AS rpe'
                if "rpe(1-10)" in link_cols
                else ("TRY_CAST(l.rpe AS DOUBLE) AS rpe" if "rpe" in link_cols else "NULL::DOUBLE AS rpe")
            )
            select_parts.extend(
                [
                    "CAST(l.plannedSessionId AS VARCHAR) AS linkedSessionId",
                    rpe_expr,
                ]
            )
            joins.append("LEFT JOIN links l ON CAST(a.activityId AS VARCHAR) = CAST(l.activityId AS VARCHAR)")
        else:
            select_parts.extend(["NULL::VARCHAR AS linkedSessionId", "NULL::DOUBLE AS rpe"])

        limit_clause = f"LIMIT {int(limit)}" if limit > 0 else ""
        sql = f"""
            SELECT {", ".join(select_parts)}
            FROM activities a
            {" ".join(joins)}
            WHERE CAST(a.athleteId AS VARCHAR) = ?
            ORDER BY {order_expr}
            {limit_clause}
        """
        df = self.store.query_df(sql, [str(athlete_id)])
        if df.empty:
            return df
        df["sportType"] = df["sportType"].map(normalize_sport_type)
        if "startTime" in df.columns and df["startTimeUtc"].isna().any():
            missing = df["startTimeUtc"].isna() & df["startTime"].notna()
            if missing.any():
                df["startTimeUtc"] = parse_timestamps_series(df["startTime"])
                df = df.sort_values("startTimeUtc", ascending=False, na_position="last").reset_index(drop=True)
        return df

    def get_feed(self, athlete_id: str, *, limit: int = 0) -> List[FastActivityItem]:
        """Materialize FastActivityItem list from vectorized DuckDB query."""
        df = self.get_feed_df(athlete_id, limit=limit)
        if df.empty:
            return []

        items: List[FastActivityItem] = []
        for row in df.itertuples(index=False):
            ts = row.startTimeUtc if pd.notna(row.startTimeUtc) else None
            items.append(
                FastActivityItem(
                    activity_id=str(row.activityId),
                    athlete_id=str(row.athleteId),
                    name=str(row.name or ""),
                    sport_type=str(row.sportType or ""),
                    start_time=ts,
                    distance_km=float(row.distanceKm) if pd.notna(row.distanceKm) else 0.0,
                    ascent_m=float(row.ascentM) if pd.notna(row.ascentM) else 0.0,
                    elapsed_sec=float(row.elapsedSec) if pd.notna(row.elapsedSec) else 0.0,
                    moving_sec=float(row.movingSec) if pd.notna(row.movingSec) else 0.0,
                    avg_hr=float(row.avgHr) if pd.notna(row.avgHr) else None,
                    trimp=float(row.trimp) if pd.notna(row.trimp) else None,
                    distance_eq_km=float(row.distanceEqKm) if pd.notna(row.distanceEqKm) else None,
                    has_timeseries=bool(row.hasTimeseries),
                    linked_session_id=(str(row.linkedSessionId) if pd.notna(row.linkedSessionId) else None),
                    rpe=float(row.rpe) if pd.notna(row.rpe) else None,
                )
            )
        return items

    @staticmethod
    def filter_df(
        df: pd.DataFrame,
        *,
        query: str = "",
        sport_types: Optional[Set[str]] = None,
        distance_range: Optional[tuple[float, float]] = None,
        ascent_range: Optional[tuple[float, float]] = None,
        duration_h_range: Optional[tuple[float, float]] = None,
        trimp_range: Optional[tuple[float, float]] = None,
        hr_range: Optional[tuple[float, float]] = None,
        dist_eq_range: Optional[tuple[float, float]] = None,
    ) -> pd.DataFrame:
        """Vectorized pandas filter over the activity feed DataFrame."""
        if df.empty:
            return df
        mask = pd.Series(True, index=df.index)
        if query.strip():
            mask &= df["name"].astype(str).str.contains(query.strip(), case=False, na=False)
        if sport_types:
            allowed = set(normalize_sport_list(sport_types))
            mask &= df["sportType"].map(normalize_sport_type).isin(allowed)
        if distance_range is not None:
            mask &= df["distanceKm"].fillna(0.0).between(distance_range[0], distance_range[1])
        if ascent_range is not None:
            mask &= df["ascentM"].fillna(0.0).between(ascent_range[0], ascent_range[1])
        if duration_h_range is not None:
            dur_h = df["movingSec"].where(df["movingSec"] > 0, df["elapsedSec"]).fillna(0.0) / 3600.0
            mask &= dur_h.between(duration_h_range[0], duration_h_range[1])
        if trimp_range is not None:
            mask &= df["trimp"].between(trimp_range[0], trimp_range[1])
        if hr_range is not None:
            mask &= df["avgHr"].between(hr_range[0], hr_range[1])
        if dist_eq_range is not None:
            mask &= df["distanceEqKm"].between(dist_eq_range[0], dist_eq_range[1])
        return df.loc[mask].reset_index(drop=True)

    def available_sport_types(self, athlete_id: str) -> Sequence[str]:
        if not self.store.table_exists("activities"):
            return []
        df = self.store.query_df(
            """
            SELECT DISTINCT UPPER(TRIM(CAST(sportType AS VARCHAR))) AS st
            FROM activities
            WHERE CAST(athleteId AS VARCHAR) = ? AND sportType IS NOT NULL AND TRIM(CAST(sportType AS VARCHAR)) <> ''
            ORDER BY st
            """,
            [str(athlete_id)],
        )
        return sort_sport_codes(df["st"].tolist()) if not df.empty else []
