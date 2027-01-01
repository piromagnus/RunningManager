"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Strava OAuth2 integration and manual sync service.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence
from urllib.parse import urlparse

import pandas as pd
import portalocker
import requests

from core.ingestion.dedup import ActivityMatchIndex, overlaps_other_provider
from persistence.csv_storage import CsvStorage
from persistence.repositories import ActivitiesRepo, SettingsRepo, TokensRepo
from services.hr_zones_service import HrZonesService
from services.lap_metrics_service import LapMetricsService
from services.metrics_service import MetricsComputationService
from services.speed_profile_service import SpeedProfileService
from services.timeseries_service import TimeseriesService
from utils.coercion import safe_int
from utils.config import Config
from utils.constants import (
    STRAVA_API_BASE,
    STRAVA_AUTH_URL,
    STRAVA_DAILY_LIMIT,
    STRAVA_DEFAULT_SCOPE,
    STRAVA_PROVIDER,
    STRAVA_RATE_LIMIT_15MIN,
    STRAVA_STREAM_KEYS,
    STRAVA_TOKEN_URL,
)
from utils.crypto import decrypt_text, encrypt_text, get_fernet
from utils.helpers import write_json_atomic
from utils.strava_merge import (
    merge_activity_row_updates,
    merge_fill_empty,
    raw_needs_enrichment,
)

LOGGER = logging.getLogger(__name__)
API_BASE = STRAVA_API_BASE
TOKEN_URL = STRAVA_TOKEN_URL


class StravaApiError(RuntimeError):
    """Structured Strava HTTP/API error with actionable user-facing diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        user_message: str,
        resource: str = "",
        field: str = "",
        code: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.user_message = user_message
        self.resource = resource
        self.field = field
        self.code = code


def _build_strava_api_error(status_code: int, body_text: str) -> StravaApiError:
    """Parse Strava error JSON into a structured, actionable StravaApiError."""
    raw_msg = (
        "Strava API rate limit exceeded"
        if status_code == 429
        else f"Strava API error {status_code}: {body_text}"
    )
    resource = field_name = code = ""
    try:
        payload = json.loads(body_text or "{}")
        errors = payload.get("errors")
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            resource = str(errors[0].get("resource") or "")
            field_name = str(errors[0].get("field") or "")
            code = str(errors[0].get("code") or "")
    except Exception:
        pass

    if status_code == 403 and resource.lower() == "application" and code.lower() == "inactive":
        user_msg = (
            "L'application API Strava est désactivée (« Application Status: Inactive », HTTP 403). "
            "Depuis le 30 juin 2026, Strava exige un abonnement Strava actif sur le compte propriétaire "
            "de l'application (Standard Tier). Réactivez-la sur https://www.strava.com/settings/api, "
            "ou utilisez Garmin Connect / l'archive GDPR Strava (gratuits)."
        )
    elif status_code == 401:
        user_msg = (
            "Autorisation Strava expirée ou révoquée (HTTP 401). "
            "Cliquez sur « Déconnecter » puis reconnectez votre compte Strava."
        )
    elif status_code == 403:
        user_msg = (
            "Accès refusé par Strava (HTTP 403). Vérifiez les permissions de votre application "
            "API (scope `activity:read_all`) ou reconnectez votre compte."
        )
    elif status_code == 429:
        user_msg = (
            "Quota API Strava atteint (HTTP 429). Réessayez dans 15 minutes ou importez "
            "une archive GDPR ZIP."
        )
    else:
        user_msg = f"Erreur API Strava (HTTP {status_code}). Réessayez plus tard."

    return StravaApiError(
        raw_msg,
        status_code=status_code,
        user_message=user_msg,
        resource=resource,
        field=field_name,
        code=code,
    )

@dataclass
class StravaService:
    storage: CsvStorage
    config: Config
    session: Optional[requests.Session] = None
    now_fn: Callable[[], dt.datetime] = field(
        default_factory=lambda: (lambda: dt.datetime.now(dt.timezone.utc))
    )
    max_retries: int = 3
    # Exposes a summary of the last sync for UI/UX (non-persistent)
    last_sync_stats: Dict[str, Any] = field(default_factory=dict)
    # Last known rate status parsed from headers/log (non-persistent)
    last_rate_status: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.session = self.session or requests.Session()
        self.activities = ActivitiesRepo(self.storage)
        self.settings = SettingsRepo(self.storage)
        self.tokens = TokensRepo(self.storage)
        self.lap_metrics = LapMetricsService(self.storage, self.config)
        self.speed_profile_service = SpeedProfileService(self.config, storage=self.storage)
        self.ts_service = TimeseriesService(self.config, storage=self.storage)
        self._fernet = None
        self._rate_log_path = self.storage.base_dir / "strava_api_log.json"

    # --- Public API -------------------------------------------------
    def authorization_url(self, state: str, approval_prompt: str = "auto") -> str:
        if not self.config.strava_client_id or not self.config.strava_redirect_uri:
            raise RuntimeError("STRAVA_CLIENT_ID and STRAVA_REDIRECT_URI must be configured")
        params = {
            "client_id": self.config.strava_client_id,
            "response_type": "code",
            "redirect_uri": self.config.strava_redirect_uri,
            "scope": STRAVA_DEFAULT_SCOPE,
            "state": state,
            "approval_prompt": approval_prompt,
        }
        query = "&".join(f"{k}={requests.utils.quote(str(v))}" for k, v in params.items())
        return f"{STRAVA_AUTH_URL}?{query}"

    def exchange_code(self, athlete_id: str, code: str) -> Dict[str, Any]:
        payload = {
            "client_id": self._require_client_id(),
            "client_secret": self._require_client_secret(),
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": self._require_redirect_uri(),
        }
        response = self._request_json("POST", STRAVA_TOKEN_URL, data=payload)
        tokens = self._extract_tokens(response)
        self._save_tokens(athlete_id, tokens)
        print(f"[Strava] Token exchange succeeded for athlete {athlete_id}")
        return {
            "access_token": tokens["access_token"],
            "expires_at": tokens["expires_at"],
        }

    def preview_sync_last_n_days(self, athlete_id: str, days: int) -> Dict[str, Any]:
        """Preview sync cost and counts without downloading details/streams.

        Returns a dict containing:
        - total_in_range: total activities returned by the listing endpoint
        - already_cached: number with existing raw JSON
        - missing_raw: number lacking raw JSON (would require download)
        - est_detail_requests: ~ missing_raw * 2 (detail + streams)
        - est_page_requests: ~ ceil(total_in_range / 200)
        - est_total_requests: est_detail_requests + est_page_requests
        - est_15min_windows_needed: ceil(est_total_requests / 100)
        - est_additional_waits: max(0, est_15min_windows_needed - 1), capped at 9
        - est_hits_daily_limit: True if est_total_requests > 1000
        """
        if days <= 0:
            raise ValueError("days must be positive")
        tokens = self._ensure_access_token(athlete_id)
        now = self.now_fn()
        after_ts = int((now - dt.timedelta(days=days)).timestamp())
        existing_raw_ids = self._existing_raw_ids()

        total = 0
        missing = 0
        # Iterate all summaries once to count
        for summary in self._iter_recent_activities(tokens["access_token"], after_ts):
            total += 1
            sid = str(summary.get("id") or "")
            if sid and sid not in existing_raw_ids:
                missing += 1

        est_page_requests = (total + 199) // 200
        est_detail_requests = missing * 2
        est_total_requests = est_detail_requests + est_page_requests
        windows_needed = (
            est_total_requests + STRAVA_RATE_LIMIT_15MIN - 1
        ) // STRAVA_RATE_LIMIT_15MIN
        additional_waits = max(0, windows_needed - 1)
        additional_waits = min(additional_waits, 9)  # soft cap (per-day window)
        hits_daily = est_total_requests > STRAVA_DAILY_LIMIT

        preview = {
            "total_in_range": total,
            "already_cached": total - missing,
            "missing_raw": missing,
            "est_detail_requests": est_detail_requests,
            "est_page_requests": est_page_requests,
            "est_total_requests": est_total_requests,
            "est_15min_windows_needed": windows_needed,
            "est_additional_waits": additional_waits,
            "est_hits_daily_limit": hits_daily,
        }
        # Keep for UI usage
        self.last_sync_stats = {**self.last_sync_stats, "preview": preview}
        return preview

    def sync_last_n_days(self, athlete_id: str, days: int) -> List[str]:
        """Sync activities over the last ``days`` and update metrics.

        Behavior:
        - Always list recent activities from Strava (after ``now - days``).
        - For each activity in that window:
          - If raw JSON is missing, fetch detail + streams, persist both, and create
            the activity row in ``activities.csv``.
          - If raw JSON exists but is incomplete (no timeseries / empty laps /
            empty polyline), fetch from the API and **merge** missing fields into
            the existing artifacts (never create a duplicate row).
          - If raw JSON is complete, cache hit: ensure ``activities.csv`` row exists.
        - After creating or merging rows, recompute metrics for touched IDs.

        Returns the list of activity IDs newly downloaded from Strava during this
        call (i.e., cache misses and enrichment fetches). Activities created from
        complete cache are not counted in the returned list.
        """
        if days <= 0:
            raise ValueError("days must be positive")

        tokens = self._ensure_access_token(athlete_id)
        now = self.now_fn()
        after_ts = int((now - dt.timedelta(days=days)).timestamp())

        existing_ids = self._existing_activity_ids()
        existing_raw_ids = self._existing_raw_ids()
        match_index = ActivityMatchIndex(self.activities.list(athleteId=athlete_id))

        imported_from_api: List[str] = []  # newly downloaded or enriched from API
        created_rows: List[str] = []  # activity rows newly created (from API or cache)
        merged_rows: List[str] = []  # existing rows that received merge fills
        duplicates_skipped: List[str] = []
        created_rows_with_ts: set[str] = set()
        created_start_dates: list[dt.date] = []

        try:
            self._sync_recent_activity_rows(
                athlete_id=athlete_id,
                access_token=tokens["access_token"],
                after_ts=after_ts,
                existing_ids=existing_ids,
                existing_raw_ids=existing_raw_ids,
                match_index=match_index,
                imported_from_api=imported_from_api,
                created_rows=created_rows,
                merged_rows=merged_rows,
                duplicates_skipped=duplicates_skipped,
                created_rows_with_ts=created_rows_with_ts,
                created_start_dates=created_start_dates,
            )
        finally:
            touched_rows = list(dict.fromkeys([*created_rows, *merged_rows]))
            self._apply_sync_metrics(
                athlete_id=athlete_id,
                created_rows=touched_rows,
                created_rows_with_ts=created_rows_with_ts,
                created_start_dates=created_start_dates,
            )
            created_from_cache = [aid for aid in created_rows if aid not in imported_from_api]
            self.last_sync_stats = {
                "days": int(days),
                "downloaded_count": len(imported_from_api),
                "created_rows_count": len(created_rows),
                "merged_rows_count": len(merged_rows),
                "duplicates_skipped": len(duplicates_skipped),
                "created_from_cache_count": len(created_from_cache),
                "downloaded_ids": list(imported_from_api),
                "created_from_cache_ids": created_from_cache,
                "merged_ids": list(merged_rows),
                "duplicate_ids": list(duplicates_skipped),
            }

        return imported_from_api

    def disconnect(self, athlete_id: str) -> bool:
        """Remove stored Strava OAuth tokens for `athlete_id`."""
        df = self.tokens.list()
        if df.empty or "athleteId" not in df.columns or "provider" not in df.columns:
            return False
        mask = (df["athleteId"].astype(str) == str(athlete_id)) & (
            df["provider"].astype(str) == STRAVA_PROVIDER
        )
        if not mask.any():
            return False
        remaining = df[~mask].reset_index(drop=True)
        self.tokens.storage.write_csv(self.tokens.file_name, remaining)
        return True

    def _sync_recent_activity_rows(
        self,
        *,
        athlete_id: str,
        access_token: str,
        after_ts: int,
        existing_ids: set[str],
        existing_raw_ids: set[str],
        match_index: ActivityMatchIndex,
        imported_from_api: List[str],
        created_rows: List[str],
        merged_rows: List[str],
        duplicates_skipped: List[str],
        created_rows_with_ts: set[str],
        created_start_dates: list[dt.date],
    ) -> None:
        for summary in self._iter_recent_activities(access_token, after_ts):
            activity_id = str(summary.get("id"))
            if not activity_id:
                continue

            # Cross-provider duplicate guard (e.g., workout already synced from Garmin)
            if activity_id not in existing_ids:
                summary_candidate = self._map_activity_row(
                    detail=summary,
                    athlete_id=athlete_id,
                    has_timeseries=False,
                    raw_path=self.config.raw_strava_dir / f"{activity_id}.json",
                )
                dup_id = match_index.find_duplicate(
                    summary_candidate,
                    extra_start_times=(summary.get("start_date"), summary.get("start_date_local")),
                )
                if dup_id is not None and dup_id != activity_id:
                    duplicates_skipped.append(activity_id)
                    existing_row = self.activities.get(dup_id) or {}
                    updates = merge_activity_row_updates(existing_row, summary_candidate)
                    # Preserve canonical provider & rawJsonPath on cross-provider merge
                    updates.pop("source", None)
                    updates.pop("rawJsonPath", None)
                    if not self._timeseries_exists(dup_id):
                        try:
                            streams = self._get_streams(access_token, activity_id)
                            if self._save_timeseries(dup_id, summary, streams):
                                updates["hasTimeseries"] = True
                                created_rows_with_ts.add(dup_id)
                        except Exception:
                            LOGGER.warning("Could not enrich missing timeseries for duplicate %s", dup_id)
                    if updates:
                        self.activities.update(dup_id, updates)
                        if dup_id not in merged_rows:
                            merged_rows.append(dup_id)
                        self._append_start_date(summary, created_start_dates)
                    continue

            has_raw = activity_id in existing_raw_ids
            raw_path = self.config.raw_strava_dir / f"{activity_id}.json"
            has_row = activity_id in existing_ids
            detail: Dict[str, Any] | None = None
            has_timeseries = self._timeseries_exists(activity_id)
            did_merge = False
            fetched_from_api = False

            if has_raw:
                detail = self._load_raw_activity(activity_id)

            needs_fetch = (not has_raw) or raw_needs_enrichment(
                detail, has_timeseries=has_timeseries
            )

            if needs_fetch:
                api_detail = self._get_activity(access_token, activity_id)
                if not api_detail:
                    if not has_raw:
                        continue
                else:
                    fetched_from_api = True
                    if has_raw and detail is not None:
                        detail = merge_fill_empty(detail, api_detail)
                        did_merge = True
                    else:
                        detail = api_detail
                    raw_path = self._save_raw_activity(detail)
                    existing_raw_ids.add(activity_id)
                    has_raw = True

                    if not has_timeseries:
                        streams = self._get_streams(access_token, activity_id)
                        has_timeseries = self._save_timeseries(activity_id, detail, streams)
                        if has_timeseries:
                            did_merge = did_merge or activity_id in existing_ids

                if fetched_from_api:
                    imported_from_api.append(activity_id)
                    try:
                        self.lap_metrics.compute_and_store(athlete_id, detail)
                    except Exception:
                        LOGGER.exception(
                            "Failed to compute lap metrics for activity %s", activity_id
                        )
            elif detail is not None and not has_row:
                try:
                    self.lap_metrics.compute_and_store(athlete_id, detail)
                except Exception:
                    LOGGER.exception(
                        "Failed to compute lap metrics from cache for activity %s",
                        activity_id,
                    )

            if detail is None:
                continue

            mapped = self._map_activity_row(
                detail=detail,
                athlete_id=athlete_id,
                has_timeseries=has_timeseries,
                raw_path=raw_path,
            )
            if not has_row:
                self.activities.create(mapped)
                existing_ids.add(activity_id)
                match_index.add(mapped)
                created_rows.append(activity_id)
                if has_timeseries:
                    created_rows_with_ts.add(activity_id)
                self._append_start_date(detail, created_start_dates)
            else:
                existing_row = self.activities.get(activity_id) or {}
                updates = merge_activity_row_updates(existing_row, mapped)
                if updates:
                    self.activities.update(activity_id, updates)
                    did_merge = True
                if did_merge and activity_id not in merged_rows:
                    merged_rows.append(activity_id)
                    if has_timeseries:
                        created_rows_with_ts.add(activity_id)
                    self._append_start_date(detail, created_start_dates)

    def _append_start_date(
        self, detail: Dict[str, Any], created_start_dates: list[dt.date]
    ) -> None:
        try:
            start_date = pd.to_datetime(
                detail.get("start_date_local") or detail.get("start_date"),
                errors="coerce", format="mixed",
            )
            if pd.notna(start_date):
                created_start_dates.append(start_date.date())
        except Exception:
            pass

    def _apply_sync_metrics(
        self,
        *,
        athlete_id: str,
        created_rows: Sequence[str],
        created_rows_with_ts: set[str],
        created_start_dates: list[dt.date],
    ) -> None:
        """Recompute activity metrics for rows created or merged during sync/import."""
        if not created_rows:
            return
        metrics_service = MetricsComputationService(self.storage, config=self.config)
        metrics_service.recompute_for_activities(created_rows)

        for created_activity_id in sorted(created_rows_with_ts):
            try:
                self.speed_profile_service.compute_all_metrics_ts(created_activity_id)
                self.speed_profile_service.compute_and_store_speed_profile(created_activity_id)
            except Exception:
                LOGGER.exception(
                    "Failed to compute metrics_ts artifacts for activity %s",
                    created_activity_id,
                )

        if created_rows_with_ts:
            metrics_service.recompute_for_activities(created_rows)

        if created_start_dates:
            zone_service = self._build_hr_zones_service()
            zone_service.backfill_borders_from_date(
                athlete_id=athlete_id,
                from_date=min(created_start_dates),
            )

    def sync_last_14_days(self, athlete_id: str) -> List[str]:
        return self.sync_last_n_days(athlete_id, 14)

    def _rows_from_raw_cache(self, athlete_id: str) -> tuple[List[Dict[str, Any]], List[str]]:
        """Return every activities row refreshed from the raw Strava files, and the Strava IDs refreshed.

        Keeps what the raw files do not know: other athletes, Garmin activities, and the user's own
        names, descriptions and race links. A Strava activity already merged into a Garmin one is skipped.
        """
        existing_df = self.activities.list()
        rows: Dict[str, Dict[str, Any]] = {str(r["activityId"]): r for r in existing_df.to_dict("records")}
        own = existing_df[existing_df["athleteId"].astype(str) == str(athlete_id)] if rows else existing_df
        match_index = ActivityMatchIndex(own)
        refreshed: List[str] = []
        raw_dir = self.config.raw_strava_dir
        for path in sorted(raw_dir.glob("*.json")) if raw_dir.exists() else []:
            try:
                detail = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                LOGGER.warning("Unreadable raw Strava file %s", path, exc_info=True)
                continue
            detail.setdefault("id", path.stem)
            activity_id = str(detail["id"])
            mapped = self._map_activity_row(detail, athlete_id, self._timeseries_exists(activity_id), path)
            current = rows.get(activity_id)
            if current is None:
                starts = (detail.get("start_date"), detail.get("start_date_local"))
                if match_index.find_duplicate(mapped, extra_start_times=starts) is not None:
                    continue
                if overlaps_other_provider(mapped, own):
                    continue
                rows[activity_id] = mapped
                match_index.add(mapped)
            else:
                known = {k: v for k, v in mapped.items() if v is not None and v != ""}
                for user_field in ("source", "name", "description"):
                    if str(current.get(user_field) or "").strip() not in {"", "nan"}:
                        known.pop(user_field, None)
                rows[activity_id] = {**current, **known}
            self.lap_metrics.compute_and_store(athlete_id, detail)
            refreshed.append(activity_id)
        return list(rows.values()), refreshed

    def rebuild_from_cache(
        self, athlete_id: str, progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> List[str]:
        """Rebuild activities from cache and recompute all metrics_ts files.
        
        Preserves existing activities and merges with cache entries.
        Forces recomputation of metrics_ts for all activities with timeseries.
        
        Args:
            athlete_id: The athlete ID to rebuild activities for
            progress_callback: Optional callback(current, total, activity_id) for metrics_ts
        """
        # The lock covers the read too: an edit made meanwhile in the UI must not be overwritten
        with self.storage.exclusive() if hasattr(self.storage, "exclusive") else contextlib.nullcontext():
            rows, activity_ids = self._rows_from_raw_cache(athlete_id)
            df = pd.DataFrame(rows, columns=self.activities.headers)
            self.activities.storage.write_csv(self.activities.file_name, df)
        athlete_rows = [r for r in rows if str(r.get("athleteId")) == str(athlete_id)]

        # Fast path on DuckDB + Parquet ZSTD: single-pass parallel cache rebuild (~100x faster)
        if hasattr(self.storage, "write_activity_dataset_batch"):
            from core.metrics.fast_rebuild import rebuild_cache_parallel

            rebuild_cache_parallel(
                self.storage,
                self.config,
                athlete_id=athlete_id,
                progress_callback=progress_callback,
            )
            return [str(r.get("activityId")) for r in athlete_rows if r.get("activityId")]

        # Clear metrics_ts files for all activities with timeseries (force recomputation)
        metrics_ts_dir = self.config.metrics_ts_dir
        if metrics_ts_dir.exists():
            for activity_id in activity_ids:
                metrics_ts_path = metrics_ts_dir / f"{activity_id}.csv"
                if metrics_ts_path.exists():
                    try:
                        metrics_ts_path.unlink()
                    except Exception:
                        pass
        
        # Clear speed profile files for all activities with timeseries (force recomputation)
        speed_profile_dir = self.config.speed_profile_dir
        if speed_profile_dir.exists():
            for activity_id in activity_ids:
                speed_profile_path = speed_profile_dir / f"{activity_id}.csv"
                if speed_profile_path.exists():
                    try:
                        speed_profile_path.unlink()
                    except Exception:
                        pass
        
        # Recompute metrics_ts for ALL activities with timeseries data for this athlete
        # This ensures all metrics_ts files are up to date after rebuilding from cache
        activities_df = self.activities.list(athleteId=athlete_id)
        all_recomputed = []
        all_activity_ids: List[str] = []
        
        # Collect activities with timeseries first to calculate total
        activities_with_ts: List[tuple[str, str]] = []  # (activity_id, activity_name)
        if not activities_df.empty:
            for _, row in activities_df.iterrows():
                activity_id = str(row.get("activityId", ""))
                if not activity_id:
                    continue
                all_activity_ids.append(activity_id)
                has_timeseries = row.get("hasTimeseries")
                if has_timeseries:
                    # Check if timeseries file exists
                    ts_path = self.config.timeseries_dir / f"{activity_id}.csv"
                    if ts_path.exists():
                        activity_name = str(row.get("name", activity_id))
                        activities_with_ts.append((activity_id, activity_name))
        
        # Process activities with progress tracking
        total_activities = len(activities_with_ts)
        for idx, (activity_id, activity_name) in enumerate(activities_with_ts, start=1):
            try:
                # Update progress
                if progress_callback:
                    progress_callback(idx, total_activities, activity_name)
                
                # Clear existing metrics_ts if any
                metrics_ts_path = metrics_ts_dir / f"{activity_id}.csv"
                if metrics_ts_path.exists():
                    metrics_ts_path.unlink()
                # Process and save all metrics_ts (HR analysis + elevation metrics)
                path = self.speed_profile_service.compute_all_metrics_ts(activity_id)
                if path is not None:
                    all_recomputed.append(activity_id)
                
                # Recompute speed profile
                try:
                    self.speed_profile_service.compute_and_store_speed_profile(activity_id)
                except Exception:
                    LOGGER.exception("Failed to recompute speed profile for activity %s", activity_id)
            except Exception:
                LOGGER.exception("Failed to recompute metrics_ts for activity %s", activity_id)
        
        # Recompute metrics and zone borders once after metrics_ts refresh.
        if all_activity_ids:
            metrics_service = MetricsComputationService(self.storage, config=self.config)
            metrics_service.recompute_for_activities(all_activity_ids)
        
        # Return all activities processed (from cache + existing)
        return [str(r.get("activityId")) for r in athlete_rows if r.get("activityId")]

    # --- OAuth helpers ----------------------------------------------
    def _ensure_access_token(self, athlete_id: str) -> Dict[str, Any]:
        tokens = self._load_tokens(athlete_id)
        now_ts = int(self.now_fn().timestamp())
        refresh_cutoff = tokens["expires_at"] - 300
        if now_ts >= refresh_cutoff:
            LOGGER.info("Refreshing Strava token for athlete %s", athlete_id)
            refreshed = self._refresh_token(tokens["refresh_token"])
            self._save_tokens(athlete_id, refreshed)
            tokens = refreshed
        return tokens

    def _refresh_token(self, refresh_token: str) -> Dict[str, Any]:
        payload = {
            "client_id": self._require_client_id(),
            "client_secret": self._require_client_secret(),
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        }
        response = self._request_json("POST", STRAVA_TOKEN_URL, data=payload)
        tokens = self._extract_tokens(response)
        if "refresh_token" not in tokens:
            tokens["refresh_token"] = refresh_token
        print("[Strava] Token refreshed")
        return tokens

    # --- API calls --------------------------------------------------
    def _iter_recent_activities(self, access_token: str, after_ts: int) -> Iterable[Dict[str, Any]]:
        page = 1
        while True:
            params = {
                "after": after_ts,
                "per_page": 200,
                "page": page,
            }
            data = self._request_json(
                "GET",
                f"{STRAVA_API_BASE}/athlete/activities",
                headers=self._auth_headers(access_token),
                params=params,
            )
            if not data:
                break
            if not isinstance(data, list):
                raise RuntimeError("Unexpected response from Strava activities endpoint")
            for item in data:
                yield item
            if len(data) < 200:
                break
            page += 1

    def _get_activity(self, access_token: str, activity_id: str) -> Dict[str, Any]:
        return self._request_json(
            "GET",
            f"{STRAVA_API_BASE}/activities/{activity_id}",
            headers=self._auth_headers(access_token),
        )

    def _get_streams(self, access_token: str, activity_id: str) -> Dict[str, Any]:
        params = {"keys": STRAVA_STREAM_KEYS, "key_by_type": "true"}
        return self._request_json(
            "GET",
            f"{STRAVA_API_BASE}/activities/{activity_id}/streams",
            headers=self._auth_headers(access_token),
            params=params,
        )

    # --- Persistence helpers ---------------------------------------
    def _existing_activity_ids(self) -> set[str]:
        df = self.activities.list()
        if df.empty:
            return set()
        return set(df["activityId"].astype(str))

    def _existing_raw_ids(self) -> set[str]:
        raw_dir = self.config.raw_strava_dir
        if not raw_dir.exists():
            return set()
        return {path.stem for path in raw_dir.glob("*.json")}

    def _timeseries_exists(self, activity_id: str) -> bool:
        if hasattr(self.storage, "read_activity_dataset"):
            try:
                ds = self.storage.read_activity_dataset("timeseries", str(activity_id))
                if ds is not None and not ds.empty:
                    return True
            except Exception:
                pass
        path = self.config.timeseries_dir / f"{activity_id}.csv"
        if not path.exists() or path.stat().st_size == 0:
            return False
        try:
            df = pd.read_csv(path)
            return not df.empty
        except Exception:
            LOGGER.warning("Unreadable timeseries for activity %s; treating as missing", activity_id)
            return False

    def _load_raw_activity(self, activity_id: str) -> Optional[Dict[str, Any]]:
        path = self.config.raw_strava_dir / f"{activity_id}.json"
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            return payload if isinstance(payload, dict) else None
        except Exception:
            LOGGER.exception("Failed to load raw Strava JSON for activity %s", activity_id)
            return None

    def _save_raw_activity(self, detail: Dict[str, Any]) -> Path:
        activity_id = str(detail.get("id"))
        path = self.config.raw_strava_dir / f"{activity_id}.json"
        return write_json_atomic(path, detail)

    def merge_and_save_raw(
        self, activity_id: str, incoming: Dict[str, Any]
    ) -> tuple[Dict[str, Any], Path, bool]:
        """Merge ``incoming`` into existing raw JSON (fill empty only) and save.

        Returns ``(merged_detail, path, changed)``.
        """
        existing = self._load_raw_activity(activity_id)
        if existing is None:
            detail = dict(incoming)
            if "id" not in detail:
                detail["id"] = int(activity_id) if str(activity_id).isdigit() else activity_id
            path = self._save_raw_activity(detail)
            return detail, path, True
        merged = merge_fill_empty(existing, incoming)
        changed = merged != existing
        path = self._save_raw_activity(merged) if changed else (
            self.config.raw_strava_dir / f"{activity_id}.json"
        )
        return merged, path, changed

    def save_timeseries_dataframe(self, activity_id: str, df: pd.DataFrame) -> bool:
        """Write a timeseries DataFrame if missing/empty; never overwrite existing data."""
        if self._timeseries_exists(activity_id):
            return False
        if df is None or df.empty:
            return False
        columns = ["timestamp", "hr", "paceKmh", "elevationM", "cadence", "lat", "lon"]
        out = df.copy()
        for col in columns:
            if col not in out.columns:
                out[col] = None
        ordered = out[columns]
        if hasattr(self.storage, "write_activity_dataset"):
            self.storage.write_activity_dataset("timeseries", str(activity_id), ordered)
        path = self.config.timeseries_dir / f"{activity_id}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered.to_csv(path, index=False)
        return True

    def upsert_activity_row_from_detail(
        self,
        *,
        athlete_id: str,
        detail: Dict[str, Any],
        has_timeseries: bool,
        raw_path: Path,
        match_index: Optional[ActivityMatchIndex] = None,
    ) -> tuple[str, bool, bool]:
        """Create or merge-fill an activities row (deduplicating across Garmin/Strava).

        Returns ``(canonical_activity_id, created, merged)``.
        """
        activity_id = str(detail.get("id"))
        mapped = self._map_activity_row(
            detail=detail,
            athlete_id=athlete_id,
            has_timeseries=has_timeseries,
            raw_path=raw_path,
        )
        existing = self.activities.get(activity_id)
        target_id = activity_id
        cross_provider = False
        if existing is None:
            idx = match_index or ActivityMatchIndex(self.activities.list(athleteId=athlete_id))
            dup_id = idx.find_duplicate(
                mapped,
                extra_start_times=(detail.get("start_date"), detail.get("start_date_local")),
            )
            if dup_id is not None and dup_id != activity_id:
                existing = self.activities.get(dup_id)
                if existing is not None:
                    target_id = dup_id
                    cross_provider = True

        if existing is None:
            self.activities.create(mapped)
            if match_index is not None:
                match_index.add(mapped)
            return activity_id, True, False
        updates = merge_activity_row_updates(existing, mapped)
        if cross_provider:
            updates.pop("source", None)
            updates.pop("rawJsonPath", None)
        if updates:
            self.activities.update(target_id, updates)
            return target_id, False, True
        return target_id, False, False

    def _save_timeseries(
        self,
        activity_id: str,
        detail: Dict[str, Any],
        streams: Dict[str, Any],
    ) -> bool:
        time_stream = self._stream_data(streams, "time")
        if not time_stream:
            return False

        start_iso = detail.get("start_date") or detail.get("start_date_local")
        try:
            base_dt = dt.datetime.fromisoformat(str(start_iso).replace("Z", "+00:00"))
        except Exception:
            base_dt = None

        hr_stream = self._stream_data(streams, "heartrate")
        vel_stream = self._stream_data(streams, "velocity_smooth")
        alt_stream = self._stream_data(streams, "altitude")
        cad_stream = self._stream_data(streams, "cadence")
        latlng_stream = self._stream_data(streams, "latlng")

        records: List[Dict[str, Any]] = []
        for idx, offset in enumerate(time_stream):
            ts_value: Optional[str]
            if base_dt is not None:
                ts_value = (base_dt + dt.timedelta(seconds=float(offset))).isoformat()
            else:
                ts_value = str(offset)
            lat: Optional[float] = None
            lon: Optional[float] = None
            if latlng_stream and idx < len(latlng_stream):
                pair = latlng_stream[idx]
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    lat = pair[0]
                    lon = pair[1]
            records.append(
                {
                    "timestamp": ts_value,
                    "hr": self._value_at(hr_stream, idx),
                    "paceKmh": self._pace_from_velocity(self._value_at(vel_stream, idx)),
                    "elevationM": self._value_at(alt_stream, idx),
                    "cadence": self._value_at(cad_stream, idx),
                    "lat": lat,
                    "lon": lon,
                }
            )
        if not records:
            return False
        df = pd.DataFrame(records)
        if hasattr(self.storage, "write_activity_dataset"):
            self.storage.write_activity_dataset("timeseries", str(activity_id), df)
        path = self.config.timeseries_dir / f"{activity_id}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return True

    # --- Mapping helpers -------------------------------------------
    def _map_activity_row(
        self,
        detail: Dict[str, Any],
        athlete_id: str,
        has_timeseries: bool,
        raw_path: Path,
    ) -> Dict[str, Any]:
        distance_m = detail.get("distance")
        ascent_m = detail.get("total_elevation_gain")
        sport_type = str(detail.get("sport_type") or detail.get("type") or "")
        title = detail.get("name")
        row = {
            "activityId": str(detail.get("id")),
            "athleteId": athlete_id,
            "source": STRAVA_PROVIDER,
            "sportType": sport_type,
            "name": str(title) if title is not None else "",
            "startTime": detail.get("start_date_local") or detail.get("start_date"),
            "distanceKm": ((float(distance_m) / 1000.0) if distance_m else None),
            "elapsedSec": detail.get("elapsed_time"),
            "movingSec": detail.get("moving_time"),
            "ascentM": float(ascent_m) if ascent_m is not None else None,
            "avgHr": detail.get("average_heartrate"),
            "maxHr": detail.get("max_heartrate"),
            "hasTimeseries": has_timeseries,
            "polyline": self._polyline(detail),
            "rawJsonPath": self._relative_to_data_dir(raw_path),
        }
        return row

    # --- Token helpers ---------------------------------------------
    def _require_client_id(self) -> str:
        if not self.config.strava_client_id:
            raise RuntimeError("STRAVA_CLIENT_ID is not configured")
        return self.config.strava_client_id

    def _require_client_secret(self) -> str:
        if not self.config.strava_client_secret:
            raise RuntimeError("STRAVA_CLIENT_SECRET is not configured")
        return self.config.strava_client_secret

    def _require_redirect_uri(self) -> str:
        if not self.config.strava_redirect_uri:
            raise RuntimeError("STRAVA_REDIRECT_URI is not configured")
        return self.config.strava_redirect_uri

    def _get_fernet(self):  # type: ignore[return-any]
        if self._fernet is None:
            self._fernet = get_fernet(self.config.encryption_key)
        return self._fernet

    def _save_tokens(self, athlete_id: str, tokens: Dict[str, Any]) -> None:
        fernet = self._get_fernet()
        row = {
            "athleteId": athlete_id,
            "provider": STRAVA_PROVIDER,
            "accessTokenEnc": encrypt_text(fernet, tokens["access_token"]),
            "refreshTokenEnc": encrypt_text(fernet, tokens["refresh_token"]),
            "expiresAt": int(tokens["expires_at"]),
        }
        self.tokens.storage.upsert(
            self.tokens.file_name,
            ["athleteId", "provider"],
            row,
        )

    def _load_tokens(self, athlete_id: str) -> Dict[str, Any]:
        df = self.tokens.list(athleteId=athlete_id)
        if df.empty:
            raise RuntimeError("No Strava tokens found for athlete")
        df = df[df["provider"] == STRAVA_PROVIDER]
        if df.empty:
            raise RuntimeError("No Strava tokens found for athlete")
        row = df.iloc[0]
        fernet = self._get_fernet()
        access = decrypt_text(fernet, str(row["accessTokenEnc"]))
        refresh = decrypt_text(fernet, str(row["refreshTokenEnc"]))
        expires = int(row.get("expiresAt") or 0)
        if not expires:
            raise RuntimeError("Stored Strava token is missing expiry")
        return {
            "access_token": access,
            "refresh_token": refresh,
            "expires_at": expires,
        }

    def _extract_tokens(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        access = payload.get("access_token")
        refresh = payload.get("refresh_token")
        expires = payload.get("expires_at")
        if not access or not refresh or not expires:
            raise RuntimeError("Strava token response missing required fields")
        return {
            "access_token": str(access),
            "refresh_token": str(refresh),
            "expires_at": int(expires),
        }

    # --- Generic helpers -------------------------------------------
    def _request_json(
        self,
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        json_payload: Optional[Dict[str, Any]] = None,
    ) -> Any:
        for attempt in range(self.max_retries):
            response = self.session.request(
                method=method,
                url=url,
                headers=headers,
                params=params,
                data=data,
                json=json_payload,
                timeout=30,
            )
            # Log and parse rate headers best-effort
            try:
                self._log_api_call(method, url, response.status_code, response.headers)
                self.last_rate_status = self._rate_status_from_headers(response.headers)
            except Exception:
                pass
            if response.status_code == 429 and attempt < self.max_retries - 1:
                retry_after = int(response.headers.get("Retry-After", "1"))
                time.sleep(min(retry_after, 60))
                continue
            if 200 <= response.status_code < 300:
                if response.content and response.content.strip():
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise RuntimeError("Strava API returned non-JSON response") from exc
                return {}
            if response.status_code == 429:
                raise _build_strava_api_error(429, response.text)
            raise _build_strava_api_error(response.status_code, response.text)
        raise RuntimeError("Strava API rate limited; retries exhausted")

    def _auth_headers(self, access_token: str) -> Dict[str, str]:
        return {"Authorization": f"Bearer {access_token}"}

    # --- Rate-limit logging and status --------------------------------
    def _log_api_call(self, method: str, url: str, status: int, headers: Dict[str, str]) -> None:
        entry = {
            "ts": self.now_fn().isoformat(),
            "method": method,
            "endpoint": self._endpoint_for_log(url),
            "status": int(status),
        }
        usage = headers.get("X-RateLimit-Usage") or headers.get("x-ratelimit-usage")
        limit = headers.get("X-RateLimit-Limit") or headers.get("x-ratelimit-limit")
        if usage:
            try:
                parts = [int(p.strip()) for p in str(usage).split(",") if p.strip()]
                if len(parts) >= 2:
                    entry["usage_short"] = parts[0]
                    entry["usage_daily"] = parts[1]
            except Exception:
                pass
        if limit:
            try:
                parts = [int(p.strip()) for p in str(limit).split(",") if p.strip()]
                if len(parts) >= 2:
                    entry["limit_short"] = parts[0]
                    entry["limit_daily"] = parts[1]
            except Exception:
                pass
        # Append JSON line under lock; keep recent ~500 entries to avoid growth
        path = self._rate_log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with portalocker.Lock(str(path), flags=portalocker.LOCK_EX):
            entries: list[dict] = []
            if path.exists() and path.stat().st_size > 0:
                try:
                    entries = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(entries, list):
                        entries = []
                except Exception:
                    entries = []
            entries.append(entry)
            if len(entries) > 500:
                entries = entries[-500:]
            path.write_text(json.dumps(entries), encoding="utf-8")

    @staticmethod
    def _endpoint_for_log(url: str) -> str:
        try:
            parsed = urlparse(url)
            # keep only path, mask tokens in path (none expected), drop query entirely
            return parsed.path
        except Exception:
            return url

    def _rate_status_from_headers(self, headers: Dict[str, str]) -> Dict[str, Any]:
        now = self.now_fn()
        limit = headers.get("X-RateLimit-Limit") or headers.get("x-ratelimit-limit")
        usage = headers.get("X-RateLimit-Usage") or headers.get("x-ratelimit-usage")
        short_limit = STRAVA_DAILY_LIMIT
        daily_limit = STRAVA_DAILY_LIMIT
        short_used = None
        daily_used = None
        try:
            if limit:
                parts = [int(p.strip()) for p in str(limit).split(",") if p.strip()]
                if len(parts) >= 2:
                    short_limit, daily_limit = parts[0], parts[1]
            if usage:
                parts = [int(p.strip()) for p in str(usage).split(",") if p.strip()]
                if len(parts) >= 2:
                    short_used, daily_used = parts[0], parts[1]
        except Exception:
            pass

        # Compute wait until next 15-min window (approx) if capped
        def seconds_to_next_quarter(dt_now: dt.datetime) -> int:
            # next boundary at minute in {0,15,30,45}
            minutes = (dt_now.minute // 15 + 1) * 15
            hour = dt_now.hour
            day = dt_now.date()
            if minutes >= 60:
                minutes -= 60
                hour = (hour + 1) % 24
                if hour == 0:
                    day = (dt_now + dt.timedelta(days=1)).date()
            next_dt = dt.datetime(
                day.year, day.month, day.day, hour, minutes, 0, tzinfo=dt_now.tzinfo
            )
            return max(0, int((next_dt - dt_now).total_seconds()))

        wait = 0
        if short_used is not None and short_used >= short_limit:
            wait = seconds_to_next_quarter(now)
        return {
            "short_used": short_used,
            "short_limit": short_limit,
            "daily_used": daily_used,
            "daily_limit": daily_limit,
            "wait_seconds": wait,
            "as_of": now.isoformat(),
        }

    def get_rate_status(self) -> Dict[str, Any]:
        """Return current rate status using last headers or from local log as fallback."""
        if self.last_rate_status:
            return self.last_rate_status
        # Fallback: compute usage counts from log entries
        path = self._rate_log_path
        now = self.now_fn()
        short_used = 0
        daily_used = 0
        short_limit = STRAVA_RATE_LIMIT_15MIN
        daily_limit = STRAVA_DAILY_LIMIT
        if path.exists() and path.stat().st_size > 0:
            try:
                entries = json.loads(path.read_text(encoding="utf-8"))
                # count entries in last 15 minutes and day
                for e in reversed(entries):
                    ts = e.get("ts")
                    if not ts:
                        continue
                    try:
                        ts_dt = dt.datetime.fromisoformat(str(ts))
                        if ts_dt.tzinfo is None:
                            ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
                    except Exception:
                        continue
                    if (now - ts_dt) <= dt.timedelta(minutes=15):
                        short_used += 1
                    if (now - ts_dt) <= dt.timedelta(days=1):
                        daily_used += 1
                    # Load limits if present in entry
                    if "limit_short" in e:
                        try:
                            short_limit = int(e["limit_short"])
                        except Exception:
                            pass
                    if "limit_daily" in e:
                        try:
                            daily_limit = int(e["limit_daily"])
                        except Exception:
                            pass
            except Exception:
                pass
        # approximate wait
        wait = 0
        if short_used >= short_limit:
            # reuse same helper logic
            wait = self._rate_status_from_headers({}).get("wait_seconds", 0)  # type: ignore[arg-type]
        status = {
            "short_used": short_used,
            "short_limit": short_limit,
            "daily_used": daily_used,
            "daily_limit": daily_limit,
            "wait_seconds": wait,
            "as_of": now.isoformat(),
        }
        self.last_rate_status = status
        return status

    def get_rate_log(self, limit: int = 5) -> List[Dict[str, Any]]:
        path = self._rate_log_path
        if not path.exists() or path.stat().st_size == 0:
            return []
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(entries, list):
                return []
            return list(reversed(entries[-limit:]))
        except Exception:
            return []

    @staticmethod
    def _stream_data(streams: Dict[str, Any], key: str) -> List[Any]:
        entry = streams.get(key)
        if isinstance(entry, dict):
            data = entry.get("data")
        else:
            data = entry
        return data or []

    @staticmethod
    def _value_at(stream: List[Any], index: int) -> Optional[Any]:
        if not stream or index >= len(stream):
            return None
        return stream[index]

    @staticmethod
    def _pace_from_velocity(velocity: Optional[Any]) -> Optional[float]:
        try:
            if velocity is None:
                return None
            return float(velocity) * 3.6
        except Exception:
            return None

    @staticmethod
    def _polyline(detail: Dict[str, Any]) -> Optional[str]:
        mapping = detail.get("map")
        if isinstance(mapping, dict):
            poly = mapping.get("summary_polyline")
            if poly:
                return str(poly)
        return None

    def _relative_to_data_dir(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.config.data_dir))
        except ValueError:
            return str(path)

    def _build_hr_zones_service(self) -> HrZonesService:
        settings = self.settings.get("coach-1") or {}
        zone_count = max(2, min(5, safe_int(settings.get("hrZoneCount"), 5)))
        window_days = max(1, safe_int(settings.get("hrZoneWindowDays"), 90))
        return HrZonesService(
            storage=self.storage,
            ts_service=self.ts_service,
            speed_profile_service=self.speed_profile_service,
            zone_count=zone_count,
            window_days=window_days,
        )
