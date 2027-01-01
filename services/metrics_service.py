"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Metrics computation pipeline for activities, weekly, and daily aggregates.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from persistence.csv_storage import CsvStorage
from persistence.repositories import (
    ActivitiesMetricsRepo,
    ActivitiesRepo,
    AthletesRepo,
    DailyMetricsRepo,
    PlannedMetricsRepo,
    PlannedSessionsRepo,
    SettingsRepo,
    WeeklyMetricsRepo,
)
from services.activity_datasets import ActivityDatasets
from services.hr_zones_service import HrZonesService
from services.interval_utils import normalize_steps
from services.lap_metrics_service import LapMetricsService
from services.planner_service import PlannerService
from services.speed_profile_service import SpeedProfileService
from services.timeseries_service import TimeseriesService
from utils.coercion import safe_float, safe_int
from utils.config import Config, load_config
from utils.constants import TRAINING_LOAD_CATEGORIES
from utils.metrics_formulas import compute_trimp_hr_reserve_from_profile
from utils.time import iso_week_start, to_date

LOGGER = logging.getLogger(__name__)


@dataclass
class MetricsComputationService:
    storage: CsvStorage
    config: Optional[Config] = None
    speed_profile_service: Optional[SpeedProfileService] = None
    timeseries_service: Optional[TimeseriesService] = None
    lap_metrics_service: Optional[LapMetricsService] = None
    hr_zones_service: Optional[HrZonesService] = None

    def __post_init__(self) -> None:
        self.activities = ActivitiesRepo(self.storage)
        self.activity_metrics = ActivitiesMetricsRepo(self.storage)
        self.sessions = PlannedSessionsRepo(self.storage)
        self.planned_metrics = PlannedMetricsRepo(self.storage)
        self.settings = SettingsRepo(self.storage)
        self.weekly_repo = WeeklyMetricsRepo(self.storage)
        self.daily_repo = DailyMetricsRepo(self.storage)
        self.athletes = AthletesRepo(self.storage)
        self.planner = PlannerService(self.storage)
        self.config = self.config or load_config()
        self.speed_profile_service = self.speed_profile_service or SpeedProfileService(
            self.config, storage=self.storage
        )
        self.timeseries_service = self.timeseries_service or TimeseriesService(self.config, storage=self.storage)
        self.lap_metrics_service = self.lap_metrics_service or LapMetricsService(self.storage, self.config)
        self.datasets = ActivityDatasets(self.config, self.storage)
        # Filled by core.metrics.fast_rebuild so values already computed by its workers are reused
        self._precomputed_hr_shift: Optional[dict[str, int]] = None
        self._precomputed_descent_m: Optional[dict[str, float]] = None
        self._hr_zones_service_override = self.hr_zones_service
        self._bike_eq_cache: Optional[Tuple[float, float, float]] = None
        self._ski_eq_cache: Optional[Tuple[float, float, float]] = None

    # ------------------------------------------------------------------
    # Public API
    def recompute_all(self, athlete_id: Optional[str] = None) -> None:
        if (
            self._hr_zones_service_override is None
            and hasattr(self.storage, "write_activity_dataset_batch")
        ):
            from core.metrics.fast_rebuild import rebuild_cache_parallel

            rebuild_cache_parallel(self.storage, self.config, athlete_id=athlete_id)
            return
        athlete_ids = list(self._target_athletes(athlete_id))
        activity_ids = self._activity_ids_for_athletes(athlete_ids)
        self._ensure_dependencies(activity_ids)
        self._recompute_for_athletes(athlete_ids, replace_all=athlete_id is None)
        self._ensure_hr_zones(activity_ids)

    def recompute_athlete(self, athlete_id: str) -> None:
        if (
            self._hr_zones_service_override is None
            and hasattr(self.storage, "write_activity_dataset_batch")
        ):
            from core.metrics.fast_rebuild import rebuild_cache_parallel

            rebuild_cache_parallel(self.storage, self.config, athlete_id=athlete_id)
            return
        activity_ids = self._activity_ids_for_athletes([athlete_id])
        self._ensure_dependencies(activity_ids)
        self._recompute_for_athletes([athlete_id], replace_all=False)
        self._ensure_hr_zones(activity_ids)

    def list_activity_ids_missing_metrics(self, athlete_id: Optional[str] = None) -> list[str]:
        """Return activity IDs present in activities.csv but missing from activities_metrics."""
        activities_df = (
            self.activities.list(athleteId=athlete_id) if athlete_id else self.activities.list()
        )
        if activities_df.empty or "activityId" not in activities_df.columns:
            return []
        activity_ids = {
            str(activity_id)
            for activity_id in activities_df["activityId"].astype(str).dropna()
            if str(activity_id).strip()
        }
        metrics_df = self.activity_metrics.list()
        if metrics_df.empty or "activityId" not in metrics_df.columns:
            return sorted(activity_ids)
        if athlete_id and "athleteId" in metrics_df.columns:
            metrics_df = metrics_df[metrics_df["athleteId"].astype(str) == str(athlete_id)]
        metrics_ids = {
            str(activity_id)
            for activity_id in metrics_df["activityId"].astype(str).dropna()
            if str(activity_id).strip()
        }
        return sorted(activity_ids - metrics_ids)

    def recompute_missing_activity_metrics(self, athlete_id: Optional[str] = None) -> list[str]:
        """Recompute metrics for activities missing from activities_metrics.csv."""
        missing_ids = self.list_activity_ids_missing_metrics(athlete_id)
        if missing_ids:
            self.recompute_for_activities(missing_ids)
        return missing_ids

    def recompute_for_activities(
        self,
        activity_ids: Sequence[str],
        *,
        skip_hr_zones: bool = False,
    ) -> None:
        """Recompute metrics for specific activities only.

        This method computes activity metrics only for the specified activities,
        then refreshes daily/weekly aggregates only from the earliest impacted
        activity date onward (per athlete). This avoids unnecessary recomputation
        of historical periods that cannot be impacted by the new rows.
        """
        if not activity_ids:
            return
        df = self.activities.list()
        if df.empty or "activityId" not in df.columns:
            return
        activity_id_set = {str(aid) for aid in activity_ids}
        subset = df[df["activityId"].astype(str).isin(activity_id_set)]
        if subset.empty or "athleteId" not in subset.columns:
            return

        self._ensure_dependencies(sorted(activity_id_set))

        hr_profiles = self._load_hr_profiles()
        athlete_ids = sorted(set(subset["athleteId"].astype(str)))

        # Compute metrics only for the specified activities (not all)
        for athlete_id in athlete_ids:
            athlete_subset = subset[subset["athleteId"].astype(str) == athlete_id]
            if athlete_subset.empty:
                continue

            # Compute metrics for just the new activities
            new_metrics_df = self._compute_activity_metrics(
                athlete_id=athlete_id,
                activities_df=athlete_subset,
                hr_profile=hr_profiles.get(athlete_id),
            )
            impacted_start_date = self._resolve_impacted_start_date(athlete_subset, new_metrics_df)

            # Upsert new activity metrics into existing table while preserving existing HR zone borders
            # (prevents wiping valid borders on an older activity and triggering a full historical cascade).
            if not new_metrics_df.empty:
                existing_metrics = self.storage.read_csv(self.activity_metrics.file_name)
                if existing_metrics.empty:
                    merged_metrics = new_metrics_df
                else:
                    zone_cols = [
                        c
                        for c in (
                            "hrZone_z1_upper",
                            "hrZone_z2_upper",
                            "hrZone_z3_upper",
                            "hrZone_z4_upper",
                            "hrZone_gmm_sample_count",
                            "hrZone_gmm_fit_date",
                            "hrZone_zone_count",
                        )
                        if c in existing_metrics.columns
                    ]
                    if zone_cols:
                        prev_rows = existing_metrics[
                            existing_metrics["activityId"].astype(str).isin(activity_id_set)
                        ][["activityId", *zone_cols]].drop_duplicates(subset=["activityId"])
                        if not prev_rows.empty:
                            prev_map = prev_rows.set_index(prev_rows["activityId"].astype(str))
                            new_metrics_df = new_metrics_df.copy()
                            for zc in zone_cols:
                                if zc not in new_metrics_df.columns:
                                    new_metrics_df[zc] = pd.Series(
                                        [None] * len(new_metrics_df),
                                        index=new_metrics_df.index,
                                        dtype="object",
                                    )
                                elif not pd.api.types.is_object_dtype(new_metrics_df[zc].dtype):
                                    new_metrics_df[zc] = new_metrics_df[zc].astype("object")
                            for r_idx, r in new_metrics_df.iterrows():
                                aid_key = str(r.get("activityId") or "")
                                if aid_key in prev_map.index:
                                    for zc in zone_cols:
                                        cur_val = new_metrics_df.at[r_idx, zc]
                                        if pd.isna(cur_val) or str(cur_val).strip() == "":
                                            new_metrics_df.at[r_idx, zc] = prev_map.at[aid_key, zc]

                    # Remove existing rows for these activity IDs
                    existing_metrics = existing_metrics[
                        ~existing_metrics["activityId"].astype(str).isin(activity_id_set)
                    ]
                    merged_metrics = pd.concat(
                        [existing_metrics, new_metrics_df], ignore_index=True
                    )
                extra_cols = [c for c in merged_metrics.columns if c not in self.activity_metrics.headers]
                merged_metrics = merged_metrics[[*self.activity_metrics.headers, *extra_cols]]
                self.storage.write_csv(self.activity_metrics.file_name, merged_metrics)

            # Refresh daily/weekly from earliest impacted date (with rolling context for daily).
            actual_metrics_df = self.activity_metrics.list(athleteId=athlete_id)
            planned_metrics_df = self.planned_metrics.list(athleteId=athlete_id)

            if impacted_start_date is None:
                weekly_df = self._build_weekly_metrics(
                    athlete_id=athlete_id,
                    actual_metrics_df=actual_metrics_df,
                    planned_metrics_df=planned_metrics_df,
                )
                daily_df = self._build_daily_metrics(
                    athlete_id=athlete_id,
                    actual_metrics_df=actual_metrics_df,
                )
            else:
                weekly_df = self._build_weekly_metrics_from_date(
                    athlete_id=athlete_id,
                    actual_metrics_df=actual_metrics_df,
                    planned_metrics_df=planned_metrics_df,
                    start_date=impacted_start_date,
                )
                daily_df = self._build_daily_metrics_from_date(
                    athlete_id=athlete_id,
                    actual_metrics_df=actual_metrics_df,
                    start_date=impacted_start_date,
                )

            self._persist_frame(self.weekly_repo, [weekly_df], {athlete_id}, replace_all=False)
            self._persist_frame(self.daily_repo, [daily_df], {athlete_id}, replace_all=False)
        if not skip_hr_zones:
            self._ensure_hr_zones(sorted(activity_id_set))

    def recompute_single_activity(self, activity_id: str) -> None:
        if not activity_id:
            return
        activities_df = self.activities.list()
        if activities_df.empty or "activityId" not in activities_df.columns:
            return
        activities_df = activities_df.copy()
        activities_df["activityId"] = activities_df["activityId"].astype(str)
        target = activities_df[activities_df["activityId"] == str(activity_id)]
        if target.empty:
            return
        self._ensure_dependencies([activity_id])
        athlete_id = str(target.iloc[0].get("athleteId") or "")
        if not athlete_id:
            return
        hr_profiles = self._load_hr_profiles()
        metrics_df = self._compute_activity_metrics(
            athlete_id=athlete_id,
            activities_df=target,
            hr_profile=hr_profiles.get(athlete_id),
        )
        if metrics_df.empty:
            return
        row = metrics_df.iloc[0].to_dict()
        self.activity_metrics.update(str(activity_id), row)

        # Refresh weekly/daily aggregates for that athlete without reprocessing all activities.
        planned_metrics_df = self.planned_metrics.list(athleteId=athlete_id)
        actual_metrics_df = self.activity_metrics.list(athleteId=athlete_id)
        weekly_df = self._build_weekly_metrics(
            athlete_id=athlete_id,
            actual_metrics_df=actual_metrics_df,
            planned_metrics_df=planned_metrics_df,
        )
        daily_df = self._build_daily_metrics(
            athlete_id=athlete_id,
            actual_metrics_df=actual_metrics_df,
        )
        self._persist_frame(self.weekly_repo, [weekly_df], {athlete_id}, replace_all=False)
        self._persist_frame(self.daily_repo, [daily_df], {athlete_id}, replace_all=False)
        self._ensure_hr_zones([activity_id])

    def recompute_for_categories(
        self, categories: Sequence[str], athlete_id: Optional[str] = None
    ) -> None:
        if not categories:
            return
        targets = {str(category).upper() for category in categories if category}
        if not targets:
            return
        activities_df = (
            self.activities.list(athleteId=athlete_id) if athlete_id else self.activities.list()
        )
        if activities_df.empty or "activityId" not in activities_df.columns:
            return
        activity_ids: set[str] = set()
        for _, row in activities_df.iterrows():
            activity_id = str(row.get("activityId") or "")
            if not activity_id:
                continue
            _, category = self._resolve_activity_category(row)
            if category in targets:
                activity_ids.add(activity_id)
        if activity_ids:
            self.recompute_for_activities(sorted(activity_ids))

    def recompute_planned_for_athlete(self, athlete_id: str) -> None:
        if not athlete_id:
            return
        planned_df = self.sessions.list(athleteId=athlete_id)
        affected_date = dt.date.today()
        if not planned_df.empty and "date" in planned_df.columns:
            parsed = pd.to_datetime(planned_df["date"], errors="coerce", format="mixed").dropna().dt.date
            if not parsed.empty:
                affected_date = parsed.min()
        self.recompute_planned_incremental(athlete_id, affected_date)

    def recompute_planned_incremental(self, athlete_id: str, affected_date: dt.date) -> None:
        if not athlete_id:
            return
        planned_df = self.sessions.list(athleteId=athlete_id)
        hr_profiles = self._load_hr_profiles()
        planned_metrics_df = self._compute_planned_metrics(
            athlete_id=athlete_id,
            planned_df=planned_df,
            hr_profile=hr_profiles.get(athlete_id),
        )
        self._persist_frame(self.planned_metrics, [planned_metrics_df], {athlete_id}, False)

        start_date = to_date(affected_date) or dt.date.today()
        actual_metrics_df = self.activity_metrics.list(athleteId=athlete_id)
        weekly_df = self._build_weekly_metrics_from_date(
            athlete_id=athlete_id,
            actual_metrics_df=actual_metrics_df,
            planned_metrics_df=planned_metrics_df,
            start_date=start_date,
        )
        self._persist_frame(self.weekly_repo, [weekly_df], {athlete_id}, False)

    # ------------------------------------------------------------------
    # Internal helpers
    def _target_athletes(self, athlete_id: Optional[str]) -> Iterable[str]:
        if athlete_id:
            return [athlete_id]
        ids: set[str] = set()
        df = self.athletes.list()
        if not df.empty and "athleteId" in df.columns:
            ids.update(df["athleteId"].astype(str))
        for repo in (self.activities, self.sessions):
            rdf = repo.list()
            if not rdf.empty and "athleteId" in rdf.columns:
                ids.update(rdf["athleteId"].astype(str))
        return sorted(ids)

    def _activity_ids_for_athletes(self, athlete_ids: Sequence[str]) -> list[str]:
        if not athlete_ids:
            return []
        df = self.activities.list()
        if df.empty or "activityId" not in df.columns or "athleteId" not in df.columns:
            return []
        filtered = df[df["athleteId"].astype(str).isin({str(aid) for aid in athlete_ids})]
        if filtered.empty:
            return []
        return sorted(filtered["activityId"].astype(str).dropna().unique().tolist())

    def _ensure_dependencies(self, activity_ids: Sequence[str]) -> None:
        """Compute metrics_ts, speed profile and lap metrics when missing."""
        if not activity_ids:
            return
        activities_df = self.activities.list()
        if activities_df.empty or "activityId" not in activities_df.columns:
            return
        wanted_ids = {str(activity_id) for activity_id in activity_ids}
        subset = activities_df[activities_df["activityId"].astype(str).isin(wanted_ids)]
        if subset.empty:
            return
        for _, row in subset.iterrows():
            activity_id = str(row.get("activityId") or "").strip()
            if not activity_id:
                continue
            has_timeseries = self._to_bool(row.get("hasTimeseries"))
            if has_timeseries and not self.datasets.exists("timeseries", activity_id):
                LOGGER.error(
                    "Activity %s is flagged hasTimeseries but its timeseries is missing; "
                    "run `python -m services.data_integrity_service --repair`",
                    activity_id,
                )
            elif has_timeseries:
                if not self.datasets.exists("metrics_ts", activity_id):
                    try:
                        self.speed_profile_service.compute_all_metrics_ts(activity_id)
                    except Exception:
                        LOGGER.exception("Could not compute metrics_ts for activity %s", activity_id)
                if not self.datasets.exists("speed_profil", activity_id):
                    try:
                        self.speed_profile_service.compute_and_store_speed_profile(activity_id)
                    except Exception:
                        LOGGER.exception("Could not compute the speed profile of activity %s", activity_id)

            if self.datasets.exists("laps", activity_id):
                continue
            athlete_id = str(row.get("athleteId") or "").strip()
            if not athlete_id:
                continue
            detail = self._load_raw_activity_detail(row)
            if detail is None:
                continue
            try:
                self.lap_metrics_service.compute_and_store(athlete_id, detail)
            except Exception:
                LOGGER.exception("Could not compute laps for activity %s", activity_id)

    def _ensure_hr_zones(self, activity_ids: Sequence[str]) -> None:
        """Backfill HR zone borders only for impacted activities that lack valid borders."""
        if not activity_ids:
            return
        activities_df = self.activities.list()
        if activities_df.empty or "activityId" not in activities_df.columns:
            return
        wanted_ids = {str(activity_id) for activity_id in activity_ids}
        subset = activities_df[activities_df["activityId"].astype(str).isin(wanted_ids)]
        if subset.empty or "athleteId" not in subset.columns:
            return
        bounds_per_athlete: dict[str, tuple[dt.date, dt.date]] = {}
        ids_per_athlete: dict[str, set[str]] = {}
        for _, row in subset.iterrows():
            athlete_id = str(row.get("athleteId") or "").strip()
            aid = str(row.get("activityId") or "").strip()
            activity_date = to_date(row.get("startTime"))
            if not athlete_id or activity_date is None:
                continue
            ids_per_athlete.setdefault(athlete_id, set()).add(aid)
            cur = bounds_per_athlete.get(athlete_id)
            if cur is None:
                bounds_per_athlete[athlete_id] = (activity_date, activity_date)
            else:
                bounds_per_athlete[athlete_id] = (min(cur[0], activity_date), max(cur[1], activity_date))
        if not bounds_per_athlete:
            return
        zone_service = self._zone_service()
        is_small_subset = len(wanted_ids) <= 5
        for athlete_id, (from_date, to_d) in bounds_per_athlete.items():
            target_set = ids_per_athlete.get(athlete_id, set())
            if not self._needs_zone_backfill(
                athlete_id,
                from_date,
                target_activity_ids=target_set if is_small_subset else None,
            ):
                continue
            try:
                zone_service.backfill_borders_from_date(
                    athlete_id=athlete_id,
                    from_date=from_date,
                    to_date=to_d if is_small_subset else None,
                )
            except Exception:
                LOGGER.exception("Could not backfill HR zones of athlete %s", athlete_id)

    def _zone_service(self) -> HrZonesService:
        if self._hr_zones_service_override is not None:
            return self._hr_zones_service_override
        zone_count, window_days = self._zone_params()
        return HrZonesService(
            storage=self.storage,
            ts_service=self.timeseries_service,
            speed_profile_service=self.speed_profile_service,
            zone_count=zone_count,
            window_days=window_days,
        )

    def _zone_params(self) -> tuple[int, int]:
        settings = self.settings.get("coach-1") or {}
        zone_count = max(2, min(5, safe_int(settings.get("hrZoneCount"), 5)))
        window_days = max(1, safe_int(settings.get("hrZoneWindowDays"), 90))
        return zone_count, window_days

    def _needs_zone_backfill(
        self,
        athlete_id: str,
        from_date: dt.date,
        *,
        target_activity_ids: Optional[set[str]] = None,
    ) -> bool:
        metrics_df = self.storage.read_csv("activities_metrics.csv")
        if metrics_df.empty or "athleteId" not in metrics_df.columns:
            return False
        if "startDate" not in metrics_df.columns or "hrZone_z1_upper" not in metrics_df.columns:
            return True
        working = metrics_df[metrics_df["athleteId"].astype(str) == str(athlete_id)].copy()
        if working.empty:
            return False
        if target_activity_ids is not None and "activityId" in working.columns:
            working = working[working["activityId"].astype(str).isin(target_activity_ids)]
            if working.empty:
                return False
        else:
            working["startDate"] = pd.to_datetime(working["startDate"], errors="coerce", format="mixed").dt.date
            working = working[working["startDate"].notna() & (working["startDate"] >= from_date)]
            if working.empty:
                return False
        z1 = pd.to_numeric(working["hrZone_z1_upper"], errors="coerce")
        return bool(z1.isna().any())

    def _load_raw_activity_detail(self, row: pd.Series) -> Optional[dict[str, Any]]:
        raw_json_path = row.get("rawJsonPath")
        if not isinstance(raw_json_path, (str, bytes)):
            return None
        path_value = raw_json_path.decode() if isinstance(raw_json_path, (bytes, bytearray)) else raw_json_path
        path_str = str(path_value).strip()
        if not path_str:
            return None
        path = self.storage.base_dir / Path(path_str)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                detail = json.load(fh)
            if isinstance(detail, dict):
                detail.setdefault("id", str(row.get("activityId") or ""))
                return detail
        except Exception:
            return None
        return None

    @staticmethod
    def _to_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        return False

    @staticmethod
    def _resolve_impacted_start_date(
        athlete_subset: pd.DataFrame,
        new_metrics_df: pd.DataFrame,
    ) -> Optional[dt.date]:
        candidates: list[dt.date] = []

        if not new_metrics_df.empty and "startDate" in new_metrics_df.columns:
            parsed = new_metrics_df["startDate"].map(to_date).dropna()
            if not parsed.empty:
                candidates.append(parsed.min())

        if not athlete_subset.empty and "startTime" in athlete_subset.columns:
            parsed = athlete_subset["startTime"].map(to_date).dropna()
            if not parsed.empty:
                candidates.append(parsed.min())

        if not candidates:
            return None
        return min(candidates)

    def _recompute_for_athletes(self, athlete_ids: Sequence[str], *, replace_all: bool) -> None:
        if not athlete_ids and not replace_all:
            return
        activity_frames: List[pd.DataFrame] = []
        planned_frames: List[pd.DataFrame] = []
        weekly_frames: List[pd.DataFrame] = []
        daily_frames: List[pd.DataFrame] = []

        hr_profiles = self._load_hr_profiles()

        for athlete_id in athlete_ids:
            activities_df = self.activities.list(athleteId=athlete_id)
            planned_df = self.sessions.list(athleteId=athlete_id)

            metrics_df = self._compute_activity_metrics(
                athlete_id=athlete_id,
                activities_df=activities_df,
                hr_profile=hr_profiles.get(athlete_id),
            )
            activity_frames.append(metrics_df)

            planned_metrics_df = self._compute_planned_metrics(
                athlete_id=athlete_id,
                planned_df=planned_df,
                hr_profile=hr_profiles.get(athlete_id),
            )
            planned_frames.append(planned_metrics_df)

            weekly_frames.append(
                self._build_weekly_metrics(
                    athlete_id=athlete_id,
                    actual_metrics_df=metrics_df,
                    planned_metrics_df=planned_metrics_df,
                )
            )
            daily_frames.append(
                self._build_daily_metrics(
                    athlete_id=athlete_id,
                    actual_metrics_df=metrics_df,
                )
            )

        athletes_set = set(athlete_ids)
        self._persist_frame(self.activity_metrics, activity_frames, athletes_set, replace_all)
        self._persist_frame(self.planned_metrics, planned_frames, athletes_set, replace_all)
        self._persist_frame(self.weekly_repo, weekly_frames, athletes_set, replace_all)
        self._persist_frame(self.daily_repo, daily_frames, athletes_set, replace_all)

    def _persist_frame(
        self,
        repo: ActivitiesMetricsRepo | PlannedMetricsRepo | WeeklyMetricsRepo | DailyMetricsRepo,
        new_frames: List[pd.DataFrame],
        athlete_ids: set[str],
        replace_all: bool,
    ) -> None:
        new_df = (
            pd.concat(new_frames, ignore_index=True)
            if new_frames
            else pd.DataFrame(columns=repo.headers)
        )
        existing = repo.list()
        if replace_all or existing.empty:
            merged = new_df if not new_df.empty else pd.DataFrame(columns=repo.headers)
        else:
            existing = existing[~existing.get("athleteId", "").astype(str).isin(athlete_ids)]
            merged = (
                pd.concat([existing, new_df], ignore_index=True)
                if not new_df.empty
                else existing.reset_index(drop=True)
            )
        merged = merged[repo.headers] if not merged.empty else pd.DataFrame(columns=repo.headers)
        self.storage.write_csv(repo.file_name, merged)

    def _build_weekly_metrics_from_date(
        self,
        athlete_id: str,
        actual_metrics_df: pd.DataFrame,
        planned_metrics_df: pd.DataFrame,
        start_date: dt.date,
    ) -> pd.DataFrame:
        cutoff_week_start = iso_week_start(start_date).date()
        # Filter inputs to >= cutoff_week_start before aggregating (avoids re-aggregating years of untouched weeks)
        if not actual_metrics_df.empty and "startDate" in actual_metrics_df.columns:
            a_dates = pd.to_datetime(actual_metrics_df["startDate"], errors="coerce", format="mixed").dt.date
            actual_slice = actual_metrics_df[a_dates.isna() | (a_dates >= cutoff_week_start)]
        else:
            actual_slice = actual_metrics_df
        if not planned_metrics_df.empty and "date" in planned_metrics_df.columns:
            p_dates = pd.to_datetime(planned_metrics_df["date"], errors="coerce", format="mixed").dt.date
            planned_slice = planned_metrics_df[p_dates.isna() | (p_dates >= cutoff_week_start)]
        else:
            planned_slice = planned_metrics_df

        recomputed_full = self._build_weekly_metrics(
            athlete_id=athlete_id,
            actual_metrics_df=actual_slice,
            planned_metrics_df=planned_slice,
        )
        if recomputed_full.empty:
            recomputed_tail = pd.DataFrame(columns=self.weekly_repo.headers)
        else:
            recomputed_full = recomputed_full.copy()
            recomputed_full["_week_date"] = pd.to_datetime(
                recomputed_full["weekStartDate"], errors="coerce", format="mixed"
            ).dt.date
            recomputed_tail = recomputed_full[
                (recomputed_full["_week_date"].isna())
                | (recomputed_full["_week_date"] >= cutoff_week_start)
            ].drop(columns=["_week_date"])

        existing_weekly = self.weekly_repo.list(athleteId=athlete_id)
        if existing_weekly.empty:
            return (
                recomputed_tail[self.weekly_repo.headers]
                if not recomputed_tail.empty
                else pd.DataFrame(columns=self.weekly_repo.headers)
            )

        existing_weekly = existing_weekly.copy()
        existing_weekly["_week_date"] = pd.to_datetime(
            existing_weekly["weekStartDate"], errors="coerce", format="mixed"
        ).dt.date
        existing_prefix = existing_weekly[
            (existing_weekly["_week_date"].isna())
            | (existing_weekly["_week_date"] < cutoff_week_start)
        ].drop(columns=["_week_date"])

        merged = pd.concat([existing_prefix, recomputed_tail], ignore_index=True)
        if merged.empty:
            return pd.DataFrame(columns=self.weekly_repo.headers)
        merged["_sort_week"] = pd.to_datetime(merged["weekStartDate"], errors="coerce", format="mixed")
        merged = merged.sort_values(["_sort_week", "isoYear", "isoWeek"]).drop(columns=["_sort_week"])
        return merged[self.weekly_repo.headers]

    def _build_daily_metrics_from_date(
        self,
        athlete_id: str,
        actual_metrics_df: pd.DataFrame,
        start_date: dt.date,
    ) -> pd.DataFrame:
        existing_daily = self.daily_repo.list(athleteId=athlete_id)
        if actual_metrics_df.empty:
            if existing_daily.empty:
                return pd.DataFrame(columns=self.daily_repo.headers)
            existing_daily = existing_daily.copy()
            existing_daily["_date"] = pd.to_datetime(existing_daily["date"], errors="coerce", format="mixed").dt.date
            prefix = existing_daily[
                (existing_daily["_date"].isna()) | (existing_daily["_date"] < start_date)
            ].drop(columns=["_date"])
            return (
                prefix[self.daily_repo.headers]
                if not prefix.empty
                else pd.DataFrame(columns=self.daily_repo.headers)
            )

        # Rolling windows (7/28) need historical context prior to start_date.
        lookback_start = start_date - dt.timedelta(days=27)
        context_metrics = actual_metrics_df.copy()
        context_metrics["_start_date"] = pd.to_datetime(
            context_metrics.get("startDate"), errors="coerce", format="mixed"
        ).dt.date
        context_metrics = context_metrics[
            context_metrics["_start_date"].notna() & (context_metrics["_start_date"] >= lookback_start)
        ].drop(columns=["_start_date"])

        recomputed_full = self._build_daily_metrics(
            athlete_id=athlete_id,
            actual_metrics_df=context_metrics,
        )
        if recomputed_full.empty:
            recomputed_tail = pd.DataFrame(columns=self.daily_repo.headers)
        else:
            recomputed_full = recomputed_full.copy()
            recomputed_full["_date"] = pd.to_datetime(recomputed_full["date"], errors="coerce", format="mixed").dt.date
            recomputed_tail = recomputed_full[
                (recomputed_full["_date"].isna()) | (recomputed_full["_date"] >= start_date)
            ].drop(columns=["_date"])

        if existing_daily.empty:
            return (
                recomputed_tail[self.daily_repo.headers]
                if not recomputed_tail.empty
                else pd.DataFrame(columns=self.daily_repo.headers)
            )

        existing_daily = existing_daily.copy()
        existing_daily["_date"] = pd.to_datetime(existing_daily["date"], errors="coerce", format="mixed").dt.date
        existing_prefix = existing_daily[
            (existing_daily["_date"].isna()) | (existing_daily["_date"] < start_date)
        ].drop(columns=["_date"])

        merged = pd.concat([existing_prefix, recomputed_tail], ignore_index=True)
        if merged.empty:
            return pd.DataFrame(columns=self.daily_repo.headers)
        merged["_sort_date"] = pd.to_datetime(merged["date"], errors="coerce", format="mixed")
        merged = merged.sort_values(["_sort_date", "dailyId"]).drop(columns=["_sort_date"])
        return merged[self.daily_repo.headers]

    # ------------------------------------------------------------------
    # Activity metrics -------------------------------------------------
    def _compute_activity_metrics(
        self,
        athlete_id: str,
        activities_df: pd.DataFrame,
        hr_profile: Optional[Tuple[float, float]],
    ) -> pd.DataFrame:
        if activities_df.empty:
            return pd.DataFrame(columns=self.activity_metrics.headers)

        rows: List[Dict[str, object]] = []
        for _, row in activities_df.iterrows():
            activity_id = str(row.get("activityId") or "")
            start = to_date(row.get("startTime"))
            if not activity_id or not start:
                continue
            distance_km = safe_float(row.get("distanceKm"))
            ascent_m = safe_float(row.get("ascentM"))
            time_sec = float(safe_int(row.get("movingSec")))
            if time_sec <= 0:
                time_sec = float(safe_int(row.get("elapsedSec")))
            avg_hr = safe_float(row.get("avgHr"))
            trimp = self._compute_trimp(avg_hr, time_sec, hr_profile)
            sport_type, category = self._resolve_activity_category(row)
            if category == "RIDE":
                distance_eq_km = self._compute_bike_distance_eq(activity_id, distance_km, ascent_m)
            elif category == "BACKCOUNTRY_SKI":
                distance_eq_km = self._compute_ski_distance_eq(activity_id, distance_km, ascent_m)
            else:
                distance_eq_km = self.planner.compute_distance_eq_km(distance_km, ascent_m)

            # Compute HR speed shift if timeseries exists (reuse precomputed cache when available)
            hr_speed_shift: Any = ""
            pre_shifts = getattr(self, "_precomputed_hr_shift", None)
            if pre_shifts is not None and activity_id in pre_shifts:
                hr_speed_shift = int(pre_shifts[activity_id])
            else:
                has_timeseries = row.get("hasTimeseries")
                if has_timeseries:
                    try:
                        ts_df = self.timeseries_service.load(activity_id)
                        if ts_df is not None and not ts_df.empty and "hr" in ts_df.columns:
                            if "lat" in ts_df.columns and "lon" in ts_df.columns:
                                ts_df = self.speed_profile_service.preprocess_timeseries(ts_df)
                                if not ts_df.empty and "hr" in ts_df.columns and "speed_km_h" in ts_df.columns:
                                    offset, _ = self.speed_profile_service.compute_hr_speed_shift(ts_df)
                                    hr_speed_shift = int(offset)
                            elif "paceKmh" in ts_df.columns:
                                ts_df = ts_df.copy()
                                ts_df["speed_km_h"] = ts_df["paceKmh"]
                                if not ts_df.empty and "hr" in ts_df.columns:
                                    offset, _ = self.speed_profile_service.compute_hr_speed_shift(ts_df)
                                    hr_speed_shift = int(offset)
                    except Exception:
                        hr_speed_shift = ""

            rows.append(
                {
                    "activityId": activity_id,
                    "athleteId": athlete_id,
                    "startDate": str(start),
                    "sportType": sport_type,
                    "category": category,
                    "source": row.get("source") or "",
                    "distanceKm": distance_km,
                    "timeSec": time_sec,
                    "ascentM": ascent_m,
                    "distanceEqKm": distance_eq_km,
                    "trimp": trimp,
                    "avgHr": avg_hr if avg_hr > 0 else "",
                    "hrSpeedShift": hr_speed_shift,
                }
            )

        df = pd.DataFrame(rows, columns=self.activity_metrics.headers if rows else None)
        if df.empty:
            return pd.DataFrame(columns=self.activity_metrics.headers)
        return df[self.activity_metrics.headers]

    def _compute_planned_metrics(
        self,
        athlete_id: str,
        planned_df: pd.DataFrame,
        hr_profile: Optional[Tuple[float, float]],
    ) -> pd.DataFrame:
        if planned_df.empty:
            return pd.DataFrame(columns=self.planned_metrics.headers)

        rows: List[Dict[str, object]] = []
        running_speed_hr_samples = self._recent_running_speed_hr_samples(athlete_id)
        for _, row in planned_df.iterrows():
            session_id = str(row.get("plannedSessionId") or "")
            if not session_id:
                continue
            date = to_date(row.get("date"))
            if not date:
                continue
            ascent = safe_float(row.get("plannedAscentM"))
            distance = safe_float(row.get("plannedDistanceKm"))
            duration = safe_int(row.get("plannedDurationSec"))

            if duration <= 0 and distance > 0:
                derived = self.planner.derive_from_distance(athlete_id, distance, ascent)
                duration = derived["durationSec"]
                distance = derived["distanceKm"]
            elif distance <= 0 and duration > 0:
                derived = self.planner.derive_from_duration(athlete_id, duration, ascent)
                distance = derived["distanceKm"]
            distance_eq = self.planner.compute_session_distance_eq(
                athlete_id,
                {
                    "type": row.get("type"),
                    "plannedDistanceKm": distance,
                    "plannedDurationSec": duration,
                    "plannedAscentM": ascent,
                },
            )
            planned_trimp = self._compute_planned_trimp(
                athlete_id=athlete_id,
                session=row,
                duration_sec=duration,
                distance_km=distance,
                hr_profile=hr_profile,
                running_speed_hr_samples=running_speed_hr_samples,
            )
            rows.append(
                {
                    "plannedSessionId": session_id,
                    "athleteId": athlete_id,
                    "date": str(date),
                    "type": row.get("type") or "",
                    "timeSec": float(duration),
                    "distanceKm": float(distance),
                    "distanceEqKm": float(distance_eq or 0.0),
                    "trimp": planned_trimp,
                }
            )
        df = pd.DataFrame(rows, columns=self.planned_metrics.headers if rows else None)
        if df.empty:
            return pd.DataFrame(columns=self.planned_metrics.headers)
        return df[self.planned_metrics.headers]

    def _load_hr_profiles(self) -> Dict[str, Tuple[float, float]]:
        profiles: Dict[str, Tuple[float, float]] = {}
        df = self.athletes.list()
        if df.empty:
            return profiles
        for _, row in df.iterrows():
            athlete_id = str(row.get("athleteId") or "")
            if not athlete_id:
                continue
            hr_rest = safe_float(row.get("hrRest"))
            hr_max = safe_float(row.get("hrMax"))
            if hr_max <= hr_rest or hr_max <= 0:
                continue
            profiles[athlete_id] = (hr_rest, hr_max)
        return profiles

    def _resolve_activity_category(self, row: pd.Series) -> Tuple[str, str]:
        raw_sport = row.get("sportType")
        sport_type = str(raw_sport).strip() if raw_sport is not None else ""
        if sport_type.lower() in {"", "nan", "none"}:
            sport_type = ""
        raw_path = row.get("rawJsonPath")
        if not sport_type and isinstance(raw_path, (str, bytes)):
            raw_path_str = (
                raw_path.decode() if isinstance(raw_path, (bytes, bytearray)) else raw_path
            )
            raw_path_str = raw_path_str.strip()
            if raw_path_str:
                sport_type = self._raw_activity_sport(raw_path_str)
        if not sport_type:
            fallback = row.get("type")
            if fallback is not None:
                fallback_str = str(fallback).strip()
                if fallback_str.lower() not in {"", "nan", "none"}:
                    sport_type = fallback_str
            if not sport_type:
                sport_type = ""
        category = self._normalize_category(sport_type)
        return sport_type or "", category

    def _raw_activity_sport(self, raw_path: str) -> str:
        path = self.storage.base_dir / Path(raw_path)
        try:
            with path.open("r", encoding="utf-8") as fh:
                detail = json.load(fh)
        except Exception:
            return ""
        return str(detail.get("sport_type") or detail.get("type") or "")

    @staticmethod
    def _normalize_category(sport_type: str) -> str:
        from core.sports import normalize_sport_type

        return normalize_sport_type(sport_type)

    @staticmethod
    def _compute_trimp(
        avg_hr: float, time_sec: float, hr_profile: Optional[Tuple[float, float]]
    ) -> float:
        return compute_trimp_hr_reserve_from_profile(avg_hr, time_sec, hr_profile)

    # ------------------------------------------------------------------
    # Weekly metrics ---------------------------------------------------
    def _build_weekly_metrics(
        self,
        athlete_id: str,
        actual_metrics_df: pd.DataFrame,
        planned_metrics_df: pd.DataFrame,
    ) -> pd.DataFrame:
        planned_agg = self._group_metrics_by_week(planned_metrics_df, "date")
        actual_agg = self._group_metrics_by_week(actual_metrics_df, "startDate")

        if planned_agg.empty and actual_agg.empty:
            return pd.DataFrame(columns=self.weekly_repo.headers)

        week_frames = [
            frame[["isoYear", "isoWeek"]]
            for frame in (planned_agg, actual_agg)
            if not frame.empty
        ]
        weeks = pd.concat(week_frames, ignore_index=True).drop_duplicates()
        records: List[Dict[str, object]] = []

        for _, wk in weeks.iterrows():
            year = int(wk["isoYear"])
            week = int(wk["isoWeek"])
            week_start = iso_week_start(dt.date.fromisocalendar(year, week, 1)).date()
            week_end = week_start + dt.timedelta(days=6)

            planned_row = planned_agg[
                (planned_agg["isoYear"] == year) & (planned_agg["isoWeek"] == week)
            ].head(1)
            actual_row = actual_agg[
                (actual_agg["isoYear"] == year) & (actual_agg["isoWeek"] == week)
            ].head(1)

            planned_time = float(planned_row["timeSec"].iloc[0]) if not planned_row.empty else 0.0
            planned_distance = (
                float(planned_row["distanceKm"].iloc[0]) if not planned_row.empty else 0.0
            )
            planned_distance_eq = (
                float(planned_row["distanceEqKm"].iloc[0]) if not planned_row.empty else 0.0
            )
            planned_trimp = float(planned_row["trimp"].iloc[0]) if not planned_row.empty else 0.0
            num_planned = int(planned_row["count"].iloc[0]) if not planned_row.empty else 0

            actual_time = float(actual_row["timeSec"].iloc[0]) if not actual_row.empty else 0.0
            actual_distance = (
                float(actual_row["distanceKm"].iloc[0]) if not actual_row.empty else 0.0
            )
            actual_distance_eq = (
                float(actual_row["distanceEqKm"].iloc[0]) if not actual_row.empty else 0.0
            )
            actual_trimp = float(actual_row["trimp"].iloc[0]) if not actual_row.empty else 0.0
            num_actual = int(actual_row["count"].iloc[0]) if not actual_row.empty else 0

            adherence = 0.0
            if planned_distance_eq > 0:
                adherence = round(min(actual_distance_eq / planned_distance_eq * 100.0, 999.0), 2)

            records.append(
                {
                    "athleteId": athlete_id,
                    "isoYear": year,
                    "isoWeek": week,
                    "weekStartDate": str(week_start),
                    "weekEndDate": str(week_end),
                    "plannedTimeSec": planned_time,
                    "actualTimeSec": actual_time,
                    "plannedDistanceKm": planned_distance,
                    "plannedDistanceEqKm": planned_distance_eq,
                    "actualDistanceKm": actual_distance,
                    "actualDistanceEqKm": actual_distance_eq,
                    "plannedTrimp": planned_trimp,
                    "actualTrimp": actual_trimp,
                    "intenseTimeSec": 0.0,
                    "easyTimeSec": actual_time,
                    "numPlannedSessions": num_planned,
                    "numActualSessions": num_actual,
                    "adherencePct": adherence,
                }
            )

        df = pd.DataFrame(records, columns=self.weekly_repo.headers if records else None)
        if df.empty:
            return pd.DataFrame(columns=self.weekly_repo.headers)
        df = df.sort_values(["isoYear", "isoWeek"]).reset_index(drop=True)
        return df[self.weekly_repo.headers]

    # ------------------------------------------------------------------
    # Daily metrics ----------------------------------------------------
    def _build_daily_metrics(
        self,
        athlete_id: str,
        actual_metrics_df: pd.DataFrame,
    ) -> pd.DataFrame:
        if actual_metrics_df.empty:
            return pd.DataFrame(columns=self.daily_repo.headers)

        filtered = actual_metrics_df.copy()
        filtered = filtered[
            filtered["category"].astype(str).str.upper().isin(TRAINING_LOAD_CATEGORIES)
        ]
        filtered["date"] = pd.to_datetime(filtered["startDate"], errors="coerce", format="mixed")
        filtered = filtered.dropna(subset=["date"])
        if filtered.empty:
            return pd.DataFrame(columns=self.daily_repo.headers)

        grouped = (
            filtered.groupby(filtered["date"].dt.date)[
                ["distanceKm", "distanceEqKm", "timeSec", "trimp", "ascentM"]
            ]
            .sum()
            .sort_index()
        )
        if grouped.empty:
            return pd.DataFrame(columns=self.daily_repo.headers)

        grouped.index = pd.to_datetime(grouped.index)
        full_index = pd.date_range(grouped.index.min(), grouped.index.max(), freq="D")
        grouped = grouped.reindex(full_index, fill_value=0.0)

        grouped["acuteDistanceKm"] = grouped["distanceKm"].rolling(window=7, min_periods=1).mean()
        grouped["chronicDistanceKm"] = (
            grouped["distanceKm"].rolling(window=28, min_periods=1).mean()
        )
        grouped["acuteTimeSec"] = grouped["timeSec"].rolling(window=7, min_periods=1).mean()
        grouped["chronicTimeSec"] = grouped["timeSec"].rolling(window=28, min_periods=1).mean()
        grouped["acuteDistanceEqKm"] = (
            grouped["distanceEqKm"].rolling(window=7, min_periods=1).mean()
        )
        grouped["chronicDistanceEqKm"] = (
            grouped["distanceEqKm"].rolling(window=28, min_periods=1).mean()
        )
        grouped["acuteTrimp"] = grouped["trimp"].rolling(window=7, min_periods=1).mean()
        grouped["chronicTrimp"] = grouped["trimp"].rolling(window=28, min_periods=1).mean()
        grouped["acuteAscentM"] = grouped["ascentM"].rolling(window=7, min_periods=1).mean()
        grouped["chronicAscentM"] = grouped["ascentM"].rolling(window=28, min_periods=1).mean()

        records = []
        for date, values in grouped.iterrows():
            records.append(
                {
                    "dailyId": f"{athlete_id}-{date.date()}",
                    "athleteId": athlete_id,
                    "date": str(date.date()),
                    "distanceKm": float(values["distanceKm"]),
                    "timeSec": float(values["timeSec"]),
                    "distanceEqKm": float(values["distanceEqKm"]),
                    "trimp": float(values["trimp"]),
                    "ascentM": float(values["ascentM"]),
                    "acuteDistanceKm": float(values["acuteDistanceKm"]),
                    "chronicDistanceKm": float(values["chronicDistanceKm"]),
                    "acuteTimeSec": float(values["acuteTimeSec"]),
                    "chronicTimeSec": float(values["chronicTimeSec"]),
                    "acuteDistanceEqKm": float(values["acuteDistanceEqKm"]),
                    "chronicDistanceEqKm": float(values["chronicDistanceEqKm"]),
                    "acuteTrimp": float(values["acuteTrimp"]),
                    "chronicTrimp": float(values["chronicTrimp"]),
                    "acuteAscentM": float(values["acuteAscentM"]),
                    "chronicAscentM": float(values["chronicAscentM"]),
                }
            )
        df = pd.DataFrame(records, columns=self.daily_repo.headers if records else None)
        if df.empty:
            return pd.DataFrame(columns=self.daily_repo.headers)
        return df[self.daily_repo.headers]

    @staticmethod
    def _group_metrics_by_week(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "isoYear",
                    "isoWeek",
                    "timeSec",
                    "distanceKm",
                    "distanceEqKm",
                    "trimp",
                    "count",
                ]
            )
        working = df.copy()
        working["date"] = pd.to_datetime(working[date_column], errors="coerce", format="mixed")
        working = working.dropna(subset=["date"])
        if working.empty:
            return pd.DataFrame(
                columns=[
                    "isoYear",
                    "isoWeek",
                    "timeSec",
                    "distanceKm",
                    "distanceEqKm",
                    "trimp",
                    "count",
                ]
            )
        working["isoYear"] = working["date"].dt.isocalendar().year
        working["isoWeek"] = working["date"].dt.isocalendar().week
        grouped = (
            working.groupby(["isoYear", "isoWeek"])
            .agg(
                timeSec=("timeSec", "sum"),
                distanceKm=("distanceKm", "sum"),
                distanceEqKm=("distanceEqKm", "sum"),
                trimp=("trimp", "sum"),
                count=("timeSec", "count"),
            )
            .reset_index()
        )
        return grouped

    def _compute_planned_trimp(
        self,
        athlete_id: str,
        session: pd.Series,
        duration_sec: int,
        distance_km: float,
        hr_profile: Optional[Tuple[float, float]],
        running_speed_hr_samples: Sequence[Tuple[float, float]],
    ) -> float:
        if hr_profile is None or duration_sec <= 0:
            return 0.0
        race_speed_target_kmh = self._planned_race_speed_target_kmh(
            session=session,
            duration_sec=duration_sec,
            distance_km=distance_km,
        )
        segments = self._planned_segments(
            athlete_id,
            session,
            hr_profile,
            running_speed_hr_samples=running_speed_hr_samples,
            race_speed_target_kmh=race_speed_target_kmh,
        )
        total = 0.0
        for seg_duration, avg_hr in segments:
            if seg_duration <= 0:
                continue
            total += self._compute_trimp(avg_hr, seg_duration, hr_profile)
        if total <= 0:
            target_hr = self._avg_hr_for_target(
                athlete_id,
                session.get("targetType"),
                session.get("targetLabel"),
                hr_profile,
                running_speed_hr_samples=running_speed_hr_samples,
                target_speed_kmh=race_speed_target_kmh,
            )
            total = self._compute_trimp(target_hr, duration_sec, hr_profile)
        return total

    def _bike_eq_factors(self) -> Tuple[float, float, float]:
        if self._bike_eq_cache is not None:
            return self._bike_eq_cache
        settings = self.settings.get("coach-1") or {}
        if "bikeEqDistance" in settings:
            dist = max(float(safe_float(settings.get("bikeEqDistance"))), 0.0)
        else:
            dist = 0.3
        if "bikeEqAscent" in settings:
            asc = max(float(safe_float(settings.get("bikeEqAscent"))), 0.0)
        else:
            asc = 0.02
        if "bikeEqDescent" in settings:
            desc = max(float(safe_float(settings.get("bikeEqDescent"))), 0.0)
        else:
            desc = 0.0
        self._bike_eq_cache = (float(dist), float(asc), float(desc))
        return self._bike_eq_cache

    def _ski_eq_factors(self) -> Tuple[float, float, float]:
        if self._ski_eq_cache is not None:
            return self._ski_eq_cache
        settings = self.settings.get("coach-1") or {}
        if "skiEqDistance" in settings:
            dist = max(float(safe_float(settings.get("skiEqDistance"))), 0.0)
        else:
            dist = 1.0
        if "skiEqAscent" in settings:
            asc = max(float(safe_float(settings.get("skiEqAscent"))), 0.0)
        elif "distanceEqFactor" in settings:
            asc = max(float(safe_float(settings.get("distanceEqFactor"))), 0.0)
        else:
            asc = 0.01
        if "skiEqDescent" in settings:
            desc = max(float(safe_float(settings.get("skiEqDescent"))), 0.0)
        else:
            desc = 0.0
        self._ski_eq_cache = (float(dist), float(asc), float(desc))
        return self._ski_eq_cache

    def _activity_descent_m(self, activity_id: str) -> float:
        """Compute total descent (m) from precomputed cache or DuckDB/Parquet/CSV timeseries."""
        pre_desc = getattr(self, "_precomputed_descent_m", None)
        if pre_desc is not None and activity_id in pre_desc:
            return float(pre_desc[activity_id])
        try:
            ts = self.timeseries_service.load(activity_id)
            if ts is not None and not ts.empty and "elevationM" in ts.columns:
                elevation = pd.to_numeric(ts["elevationM"], errors="coerce").ffill()
                diffs = elevation.diff()
                if diffs is not None and not diffs.empty:
                    return float((-diffs[diffs < 0].sum()) if (diffs < 0).any() else 0.0)
        except Exception:
            return 0.0
        return 0.0

    def _compute_bike_distance_eq(
        self, activity_id: str, distance_km: float, ascent_m: float
    ) -> float:
        dist_f, asc_f, desc_f = self._bike_eq_factors()
        distance = max(float(distance_km or 0.0), 0.0)
        ascent = max(float(ascent_m or 0.0), 0.0)
        descent = self._activity_descent_m(activity_id) if (desc_f > 0 and activity_id) else 0.0
        return distance * dist_f + ascent * asc_f + descent * desc_f

    def _compute_ski_distance_eq(
        self, activity_id: str, distance_km: float, ascent_m: float
    ) -> float:
        dist_f, asc_f, desc_f = self._ski_eq_factors()
        distance = max(float(distance_km or 0.0), 0.0)
        ascent = max(float(ascent_m or 0.0), 0.0)
        descent = self._activity_descent_m(activity_id) if (desc_f > 0 and activity_id) else 0.0
        return distance * dist_f + ascent * asc_f + descent * desc_f

    def _planned_segments(
        self,
        athlete_id: str,
        session: pd.Series,
        hr_profile: Optional[Tuple[float, float]],
        running_speed_hr_samples: Sequence[Tuple[float, float]],
        race_speed_target_kmh: Optional[float] = None,
    ) -> List[Tuple[int, float]]:
        segments: List[Tuple[int, float]] = []
        fundamental_hr = self._avg_hr_for_target(
            athlete_id,
            None,
            "Fundamental",
            hr_profile,
            running_speed_hr_samples=running_speed_hr_samples,
        )
        duration = safe_int(session.get("plannedDurationSec"))
        steps_payload = session.get("stepsJson")
        if isinstance(steps_payload, float) and pd.isna(steps_payload):
            steps_payload = ""
        if not steps_payload:
            avg_hr = self._avg_hr_for_target(
                athlete_id,
                session.get("targetType"),
                session.get("targetLabel"),
                hr_profile,
                running_speed_hr_samples=running_speed_hr_samples,
                target_speed_kmh=race_speed_target_kmh,
            )
            if duration > 0:
                segments.append((duration, avg_hr))
            return segments

        if isinstance(steps_payload, dict):
            steps = steps_payload
        elif isinstance(steps_payload, str):
            try:
                steps = json.loads(steps_payload)
            except Exception:
                if duration > 0:
                    segments.append((duration, fundamental_hr))
                return segments
        else:
            if duration > 0:
                segments.append((duration, fundamental_hr))
            return segments

        try:
            normalised = normalize_steps(steps)
        except Exception:
            if duration > 0:
                segments.append((duration, fundamental_hr))
            return segments

        def _segment_hr(block: Dict[str, Any]) -> float:
            kind = (block.get("kind") or "recovery").lower()
            if kind == "run":
                return self._avg_hr_for_target(
                    athlete_id,
                    block.get("targetType"),
                    block.get("targetLabel"),
                    hr_profile,
                    running_speed_hr_samples=running_speed_hr_samples,
                )
            return fundamental_hr

        for block in normalised["preBlocks"]:
            sec = safe_int(block.get("sec"))
            if sec > 0:
                segments.append((sec, _segment_hr(block)))

        between = normalised.get("betweenBlock")
        between_sec = safe_int((between or {}).get("sec"))
        between_hr = _segment_hr(between) if between and between_sec > 0 else fundamental_hr

        loops = normalised["loops"] or []
        loop_count = len(loops)
        for loop_index, loop in enumerate(loops):
            actions = loop.get("actions") or []
            repeats = max(1, safe_int(loop.get("repeats")) or 1)
            for _ in range(repeats):
                for action in actions:
                    sec = safe_int(action.get("sec"))
                    if sec <= 0:
                        continue
                    segments.append((sec, _segment_hr(action)))
            if between_sec > 0 and loop_count > 1 and loop_index < loop_count - 1:
                segments.append((between_sec, between_hr))

        for block in normalised["postBlocks"]:
            sec = safe_int(block.get("sec"))
            if sec > 0:
                segments.append((sec, _segment_hr(block)))
        return segments

    def _avg_hr_for_target(
        self,
        athlete_id: str,
        target_type: Optional[str],
        target_label: Optional[str],
        hr_profile: Optional[Tuple[float, float]],
        running_speed_hr_samples: Sequence[Tuple[float, float]],
        target_speed_kmh: Optional[float] = None,
    ) -> float:
        target_kind = str(target_type or "").strip().lower()
        if target_kind in {"speed", "race"}:
            if target_speed_kmh is None and target_kind == "speed":
                target_speed_kmh = self._parse_speed_target_kmh(target_label)
            estimated_hr = self._estimate_mean_hr_for_speed(
                target_speed_kmh,
                running_speed_hr_samples,
            )
            if estimated_hr is not None:
                return estimated_hr
        label = target_label or ""
        if target_kind == "sensation":
            label = "Fundamental"
        if target_kind in {"hr", "pace"} and not label:
            label = target_label or "Fundamental"
        threshold = None
        if label:
            threshold = self.planner.resolve_threshold_target(athlete_id, label)
        if threshold:
            hr_min = safe_float(threshold.get("hrMin"))
            hr_max = safe_float(threshold.get("hrMax"))
            if hr_max > 0 and hr_min > 0:
                return (hr_min + hr_max) / 2.0
        if hr_profile:
            hr_rest, hr_max = hr_profile
            if hr_max > hr_rest:
                return hr_rest + 0.6 * (hr_max - hr_rest)
        return 0.0

    @staticmethod
    def _planned_race_speed_target_kmh(
        session: pd.Series,
        duration_sec: int,
        distance_km: float,
    ) -> Optional[float]:
        target_kind = str(session.get("targetType") or "").strip().lower()
        session_type = str(session.get("type") or "").strip().upper()
        if target_kind != "race" and session_type != "RACE":
            return None
        if duration_sec <= 0:
            return None
        resolved_distance_km = distance_km if distance_km > 0 else safe_float(session.get("plannedDistanceKm"))
        if resolved_distance_km <= 0:
            return None
        speed_kmh = (resolved_distance_km * 3600.0) / float(duration_sec)
        if not math.isfinite(speed_kmh) or speed_kmh <= 0:
            return None
        return speed_kmh

    @staticmethod
    def _parse_speed_target_kmh(value: object) -> Optional[float]:
        if value in (None, ""):
            return None
        raw = str(value).strip().replace(",", ".")
        if not raw:
            return None
        match = re.search(r"[-+]?\d*\.?\d+", raw)
        if not match:
            return None
        try:
            speed = float(match.group(0))
        except Exception:
            return None
        if not math.isfinite(speed) or speed <= 0:
            return None
        return speed

    @staticmethod
    def _estimate_mean_hr_for_speed(
        target_speed_kmh: Optional[float],
        running_speed_hr_samples: Sequence[Tuple[float, float]],
    ) -> Optional[float]:
        if (
            target_speed_kmh is None
            or not math.isfinite(target_speed_kmh)
            or target_speed_kmh <= 0
            or not running_speed_hr_samples
        ):
            return None
        weighted_hr = 0.0
        weight_sum = 0.0
        for speed_kmh, avg_hr in running_speed_hr_samples:
            if (
                not math.isfinite(speed_kmh)
                or speed_kmh <= 0
                or not math.isfinite(avg_hr)
                or avg_hr <= 0
            ):
                continue
            # Favor sessions that are closest to the requested target speed.
            weight = 1.0 / (abs(speed_kmh - target_speed_kmh) + 0.25)
            weighted_hr += avg_hr * weight
            weight_sum += weight
        if weight_sum <= 0:
            return None
        return weighted_hr / weight_sum

    def _recent_running_speed_hr_samples(self, athlete_id: str) -> List[Tuple[float, float]]:
        activities_df = self.activities.list(athleteId=athlete_id)
        if activities_df.empty:
            return []
        ordered = activities_df.copy()
        if "startTime" in ordered.columns:
            ordered["_start"] = pd.to_datetime(
                ordered["startTime"], errors="coerce", format="mixed", utc=True
            )
            ordered = ordered.sort_values("_start", ascending=False, na_position="last")
        samples: List[Tuple[float, float]] = []
        for _, row in ordered.iterrows():
            _, category = self._resolve_activity_category(row)
            if category not in {"RUN", "TRAIL_RUN"}:
                continue
            distance_km = safe_float(row.get("distanceKm"))
            moving_sec = safe_float(row.get("movingSec"))
            avg_hr = safe_float(row.get("avgHr"))
            if distance_km <= 0 or moving_sec <= 0 or avg_hr <= 0:
                continue
            speed_kmh = (distance_km * 3600.0) / moving_sec
            if not math.isfinite(speed_kmh) or speed_kmh <= 0:
                continue
            samples.append((speed_kmh, avg_hr))
            if len(samples) >= 5:
                break
        return samples
