"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Python API integration for importing Garmin Connect activities.
Supports direct in-UI login (with optional 2-step MFA), Fernet-encrypted token
persistence (passwords are never stored), disconnect, and incremental sync.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import datetime as dt
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import pandas as pd
from garminconnect import Garmin

from core.ingestion.dedup import ActivityMatchIndex
from core.ingestion.merge import merge_activity_row_updates
from core.ingestion.metadata import ActivityMetadataService
from persistence.csv_storage import CsvStorage
from persistence.repositories import ActivitiesRepo
from services.lap_metrics_service import LapMetricsService
from services.metrics_service import MetricsComputationService
from utils.config import Config, redact
from utils.crypto import decrypt_text, encrypt_text, get_fernet
from utils.helpers import write_json_atomic

LOGGER = logging.getLogger(__name__)
GARMIN_PROVIDER = "garmin"
PAGE_SIZE = 100
DEFAULT_SYNC_WORKERS = 6
VALID_GARMIN_DOMAINS = frozenset({"garmin.com", "garmin.cn"})


class GarminClient(Protocol):
    """Subset of Garmin Connect's client used by this integration."""

    def login(self, tokenstore: str | None = None) -> Any: ...

    def resume_login(self, client_state: dict[str, Any], mfa_code: str) -> Any: ...

    def get_activities(
        self, start: int = 0, limit: int = 20, activitytype: str | None = None
    ) -> list[dict[str, Any]] | dict[str, Any]: ...

    def get_activity(self, activity_id: str) -> dict[str, Any]: ...

    def get_activity_details(self, activity_id: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class GarminConnectionInfo:
    """Non-secret metadata describing the active encrypted Garmin session."""

    connected: bool
    domain: str = "garmin.com"
    account_hint: str = ""
    display_name: str = ""


@dataclass
class GarminConnectResult:
    """Result of an interactive Garmin Connect login attempt."""

    status: str  # "connected" | "needs_mfa"
    domain: str = "garmin.com"
    account_hint: str = ""
    display_name: str = ""
    mfa_method: str = ""
    client: Any = None
    mfa_state: Any = None


@dataclass
class GarminImportService:
    """Import Garmin Connect activities into RunningManager's data store."""

    storage: CsvStorage
    config: Config
    client_factory: Callable[..., GarminClient] = Garmin
    last_sync_stats: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.activities = ActivitiesRepo(self.storage)

    def _try_fernet(self) -> Any:
        try:
            return get_fernet(self.config.encryption_key)
        except Exception:
            return None

    @property
    def has_encryption_key(self) -> bool:
        return self._try_fernet() is not None

    @property
    def is_connected(self) -> bool:
        return self.connection_info().connected

    @property
    def is_ready(self) -> bool:
        return self.is_connected or bool(self.config.garmin_email and self.config.garmin_password)

    def connection_info(self) -> GarminConnectionInfo:
        """Return status and non-secret metadata for the stored encrypted Garmin session."""
        fernet = self._try_fernet()
        if fernet is None:
            return GarminConnectionInfo(connected=False, domain=self.config.garmin_domain)
        session = self._load_stored_session(fernet)
        if not session:
            return GarminConnectionInfo(connected=False, domain=self.config.garmin_domain)
        return GarminConnectionInfo(
            connected=True,
            domain=str(session.get("domain") or self.config.garmin_domain),
            account_hint=str(session.get("account_hint") or ""),
            display_name=str(session.get("display_name") or ""),
        )

    def connect(
        self,
        email: str,
        password: str,
        *,
        domain: str = "garmin.com",
        mfa_code: str | None = None,
    ) -> GarminConnectResult:
        """Authenticate via UI credentials and persist only the Fernet-encrypted OAuth token.

        Passwords are never persisted to disk. If `mfa_code` is provided upfront (e.g. TOTP
        authenticator), passes it via `prompt_mfa`; otherwise uses `return_on_mfa=True` and
        returns `status="needs_mfa"` with the transient session for `complete_mfa()`.
        """
        clean_email = (email or "").strip()
        clean_password = password or ""
        clean_domain = (domain or "garmin.com").strip().lower()
        clean_mfa = (mfa_code or "").strip()
        if not clean_email or not clean_password:
            raise ValueError("L'email et le mot de passe Garmin sont requis.")
        if clean_domain not in VALID_GARMIN_DOMAINS:
            raise ValueError("Le domaine Garmin doit être garmin.com ou garmin.cn.")

        fernet = self._require_fernet()
        client_kwargs: dict[str, Any] = {
            "email": clean_email,
            "password": clean_password,
            "is_cn": (clean_domain == "garmin.cn"),
        }
        if clean_mfa:
            client_kwargs["prompt_mfa"] = lambda: clean_mfa
            client_kwargs["return_on_mfa"] = False
        else:
            client_kwargs["return_on_mfa"] = True

        client = self.client_factory(**client_kwargs)
        result = client.login()
        account_hint = redact(clean_email)

        if isinstance(result, tuple) and len(result) == 2 and result[0] == "needs_mfa":
            mfa_state = result[1]
            mfa_method = str(mfa_state.get("method") or "") if isinstance(mfa_state, dict) else ""
            return GarminConnectResult(
                status="needs_mfa",
                domain=clean_domain,
                account_hint=account_hint,
                mfa_method=mfa_method,
                client=client,
                mfa_state=mfa_state,
            )

        display_name = self._extract_display_name(client)
        saved = self._persist_encrypted_token(
            client,
            fernet,
            self._encrypted_token_file(),
            domain=clean_domain,
            account_hint=account_hint,
            display_name=display_name,
        )
        if not saved:
            raise RuntimeError("Connexion Garmin réussie mais aucun jeton de session n'a pu être sauvegardé.")
        return GarminConnectResult(
            status="connected",
            domain=clean_domain,
            account_hint=account_hint,
            display_name=display_name,
        )

    def complete_mfa(
        self,
        client: GarminClient,
        mfa_state: Any,
        mfa_code: str,
        *,
        domain: str = "garmin.com",
        account_hint: str = "",
    ) -> GarminConnectResult:
        """Finish a 2-step MFA Garmin login and persist the encrypted OAuth session token."""
        clean_code = (mfa_code or "").strip()
        if not clean_code:
            raise ValueError("Saisissez le code MFA Garmin.")

        fernet = self._require_fernet()
        client.resume_login(mfa_state, clean_code)
        display_name = self._extract_display_name(client)
        saved = self._persist_encrypted_token(
            client,
            fernet,
            self._encrypted_token_file(),
            domain=domain,
            account_hint=account_hint,
            display_name=display_name,
        )
        if not saved:
            raise RuntimeError("Validation MFA réussie mais aucun jeton de session n'a pu être sauvegardé.")
        return GarminConnectResult(
            status="connected",
            domain=domain,
            account_hint=account_hint,
            display_name=display_name,
        )

    def disconnect(self) -> bool:
        """Delete the stored encrypted Garmin session token."""
        token_file = self._encrypted_token_file()
        if token_file.exists():
            token_file.unlink()
            return True
        return False

    @staticmethod
    def _summary_needs_activity_fetch(summary: dict[str, Any]) -> bool:
        """True only when list summary lacks key fields (saves 1 HTTP call/activity on rich lists)."""
        has_name = bool(summary.get("activityName") or summary.get("name"))
        has_dist = summary.get("distance") is not None or summary.get("distanceInMeters") is not None
        has_dur = summary.get("duration") is not None or summary.get("elapsed_time") is not None
        has_desc_key = "description" in summary
        return not (has_name and has_dist and has_dur and has_desc_key)

    @classmethod
    def build_timeseries_df(
        cls,
        details: dict[str, Any],
        start_time: Any,
    ) -> pd.DataFrame:
        descriptors = details.get("metricDescriptors")
        detail_metrics = details.get("activityDetailMetrics")
        if not isinstance(descriptors, list) or not isinstance(detail_metrics, list):
            return pd.DataFrame()

        metric_indexes = {
            # Garmin states each column's position in metricsIndex; the list order is not guaranteed
            str(descriptor.get("key")): int(descriptor.get("metricsIndex", index))
            for index, descriptor in enumerate(descriptors)
            if isinstance(descriptor, dict) and descriptor.get("key")
        }
        timestamp_index = metric_indexes.get("directTimestamp")
        if timestamp_index is None:
            return pd.DataFrame()

        base_time = cls._parse_datetime(start_time)
        rows: list[dict[str, Any]] = []
        for sample in detail_metrics:
            if not isinstance(sample, dict) or not isinstance(sample.get("metrics"), list):
                continue
            values = sample["metrics"]
            if timestamp_index >= len(values):
                continue
            timestamp = cls._sample_datetime(values[timestamp_index], base_time)
            if timestamp is None:
                continue

            speed = cls._metric_value(values, metric_indexes, "directSpeed")
            rows.append(
                {
                    "timestamp": timestamp.isoformat(),
                    "hr": cls._metric_value(values, metric_indexes, "directHeartRate"),
                    "paceKmh": speed * 3.6 if speed is not None else None,
                    "elevationM": cls._metric_value(values, metric_indexes, "directElevation"),
                    "cadence": cls._first_metric_value(
                        values,
                        metric_indexes,
                        "directRunCadence",
                        "directCadence",
                    ),
                    "lat": cls._metric_value(values, metric_indexes, "directLatitude"),
                    "lon": cls._metric_value(values, metric_indexes, "directLongitude"),
                }
            )
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        # Without GPS or heart rate a column holds only None: keep it numeric, never an untyped column
        numeric = [c for c in df.columns if c != "timestamp"]
        df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
        return df

    @classmethod
    def normalize_laps(cls, splits: Any) -> list[dict[str, Any]]:
        """Map Garmin `lapDTOs` to the lap fields LapMetricsService reads (Strava naming)."""
        raw_laps = splits.get("lapDTOs") if isinstance(splits, dict) else None
        if not isinstance(raw_laps, list):
            raise ValueError("Garmin returned invalid lap data")
        laps: list[dict[str, Any]] = []
        for position, lap in enumerate(raw_laps, start=1):
            if not isinstance(lap, dict):
                continue
            started_at = cls._parse_datetime(lap.get("startTimeGMT"))
            elapsed = cls._first_number(lap, "elapsedDuration", "duration")
            laps.append(
                {
                    "lap_index": int(lap.get("lapIndex") or position),
                    "start_date": started_at.isoformat() if started_at is not None else "",
                    "distance": cls._first_number(lap, "distance"),
                    "elapsed_time": elapsed,
                    "moving_time": cls._first_number(lap, "movingDuration", "duration") or elapsed,
                    "total_elevation_gain": cls._first_number(lap, "elevationGain"),
                    "average_heartrate": cls._first_number(lap, "averageHR"),
                    "max_heartrate": cls._first_number(lap, "maxHR"),
                    "average_speed": cls._first_number(lap, "averageMovingSpeed", "averageSpeed"),
                }
            )
        return laps

    def _fetch_laps(self, client: GarminClient, activity_id: str) -> list[dict[str, Any]] | None:
        """Return the activity's laps, or None when Garmin cannot provide them (retried at the next sync)."""
        fetch = getattr(client, "get_activity_splits", None)
        if fetch is None:
            return None
        try:
            return self.normalize_laps(fetch(activity_id))
        except Exception:
            LOGGER.warning("Could not fetch laps of Garmin activity %s", activity_id, exc_info=True)
            return None

    def backfill_laps(
        self,
        athlete_id: str,
        activity_ids: list[str] | None = None,
        *,
        client: GarminClient | None = None,
        max_workers: int = DEFAULT_SYNC_WORKERS,
    ) -> list[str]:
        """Download and store the laps of Garmin activities imported without them."""
        acts = self.activities.list(athleteId=athlete_id)
        if acts.empty:
            return []
        garmin_ids = acts.loc[acts["source"].astype(str) == GARMIN_PROVIDER, "activityId"].astype(str)
        wanted = set(garmin_ids) if activity_ids is None else set(garmin_ids) & {str(a) for a in activity_ids}
        if hasattr(self.storage, "activity_dataset_ids"):
            wanted -= self.storage.activity_dataset_ids("laps")
        # An activity without laps keeps `"laps": []` in its raw file, so it is asked for only once
        todo = [aid for aid in sorted(wanted) if "laps" not in (self._load_raw_activity(aid) or {"laps": []})]
        if not todo:
            return []
        garmin = client or self._authenticated_client(None)
        lap_service = LapMetricsService(self.storage, self.config)
        stored: list[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), len(todo)))) as pool:
            for aid, laps in zip(todo, pool.map(lambda a: self._fetch_laps(garmin, a), todo), strict=True):
                raw = self._load_raw_activity(aid)
                if laps is None or raw is None:
                    continue
                raw["laps"] = laps
                write_json_atomic(self._raw_activity_path(aid), raw)
                if laps:
                    lap_service.compute_and_store(athlete_id, raw)
                    stored.append(aid)
        return stored

    def _raw_activity_path(self, activity_id: str) -> Path:
        return self.config.data_dir / "raw" / GARMIN_PROVIDER / f"{activity_id}.json"

    def _persist_timeseries_batch(self, ts_by_id: dict[str, pd.DataFrame]) -> None:
        if not ts_by_id:
            return
        if len(ts_by_id) > 1 and hasattr(self.storage, "write_activity_dataset_batch"):
            frames: list[pd.DataFrame] = []
            for aid, df in ts_by_id.items():
                tagged = df.copy()
                tagged.insert(0, "activityId", str(aid))
                frames.append(tagged)
            combined = pd.concat(frames, ignore_index=True)
            self.storage.write_activity_dataset_batch("timeseries", combined, replace_all=False)
            return
        for aid, df in ts_by_id.items():
            if hasattr(self.storage, "write_activity_dataset"):
                self.storage.write_activity_dataset("timeseries", aid, df)
            else:
                path = self.config.timeseries_dir / f"{aid}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(path, index=False)

    def _batch_persist_activities(
        self,
        new_rows: list[dict[str, Any]],
        row_updates: dict[str, dict[str, Any]],
    ) -> None:
        """Persist all new rows and duplicate updates in one single table write."""
        # The lock covers the read too: an edit made meanwhile in the UI must not be overwritten
        with self.storage.exclusive() if hasattr(self.storage, "exclusive") else contextlib.nullcontext():
            self._batch_persist_activities_locked(new_rows, row_updates)

    def _batch_persist_activities_locked(
        self,
        new_rows: list[dict[str, Any]],
        row_updates: dict[str, dict[str, Any]],
    ) -> None:
        if not new_rows and not row_updates:
            return
        existing_df = self.activities.list()
        if existing_df.empty:
            out_df = pd.DataFrame(new_rows, columns=self.activities.headers)
        else:
            working = existing_df.copy()
            for col in self.activities.headers:
                if col not in working.columns:
                    working[col] = ""
            if row_updates:
                id_series = working["activityId"].astype(str)
                for aid, upd in row_updates.items():
                    mask = id_series == str(aid)
                    if mask.any():
                        idx = working.index[mask][0]
                        for k, v in upd.items():
                            if k not in working.columns:
                                working[k] = ""
                            if not pd.api.types.is_object_dtype(working[k].dtype) and isinstance(v, str):
                                working[k] = working[k].astype("object")
                            working.at[idx, k] = v
            if new_rows:
                add_df = pd.DataFrame(new_rows, columns=self.activities.headers)
                out_df = pd.concat([working, add_df], ignore_index=True)
            else:
                out_df = working
        extra_cols = [c for c in out_df.columns if c not in self.activities.headers]
        out_df = out_df[[*self.activities.headers, *extra_cols]]
        self.storage.write_csv(self.activities.file_name, out_df)

    def sync_last_n_days(
        self,
        athlete_id: str,
        days: int,
        mfa_code: str | None = None,
        *,
        max_workers: int = DEFAULT_SYNC_WORKERS,
        progress_callback: Callable[[int, int, str, str], None] | None = None,
    ) -> list[str]:
        """Fetch new activities from Garmin (concurrently) and batch-persist + recompute metrics."""
        if not athlete_id.strip():
            raise ValueError("athlete_id must not be empty")
        if days <= 0:
            raise ValueError("days must be positive")

        def _report(done: int, total: int, stage: str, detail: str = "") -> None:
            if progress_callback is not None:
                try:
                    progress_callback(done, total, stage, detail)
                except Exception:
                    pass

        t_start = time.perf_counter()
        timings_ms: dict[str, float] = {}

        _report(0, 1, "auth", "Connexion à Garmin Connect...")
        t0 = time.perf_counter()
        client = self._authenticated_client(mfa_code)
        timings_ms["auth_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
        t0 = time.perf_counter()
        _report(0, 1, "list", "Récupération de la liste des activités Garmin...")
        summaries: list[dict[str, Any]] = []
        invalid_date_count = 0
        offset = 0
        while True:
            page = client.get_activities(start=offset, limit=PAGE_SIZE)
            if not isinstance(page, list):
                raise RuntimeError("Garmin Connect returned an invalid activity list")
            if not page:
                break
            reached_cutoff = False
            for summary in page:
                started_at = self._activity_datetime(summary)
                if started_at is None:
                    invalid_date_count += 1
                    LOGGER.warning("Skipping Garmin activity with an invalid start time")
                    continue
                if started_at < cutoff:
                    reached_cutoff = True
                    continue
                summaries.append(summary)
            offset += len(page)
            if len(page) < PAGE_SIZE or reached_cutoff:
                break
        timings_ms["list_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # Phase 2: Fast in-memory classification (1 DB read total instead of O(N^2))
        t0 = time.perf_counter()
        all_acts_df = self.activities.list()
        existing_rows_by_id: dict[str, dict[str, Any]] = {}
        if not all_acts_df.empty and "activityId" in all_acts_df.columns:
            for _, r in all_acts_df.iterrows():
                aid_str = str(r.get("activityId") or "")
                if aid_str:
                    existing_rows_by_id[aid_str] = dict(r)
        athlete_acts_df = (
            all_acts_df[all_acts_df["athleteId"].astype(str) == str(athlete_id)]
            if not all_acts_df.empty and "athleteId" in all_acts_df.columns
            else pd.DataFrame()
        )
        existing_ids = set(existing_rows_by_id.keys())
        match_index = ActivityMatchIndex(athlete_acts_df)
        metadata_svc = ActivityMetadataService(self.storage)
        state_map = metadata_svc.load_state_map()

        state_updates: dict[str, dict[str, Any]] = {}
        remote_proposal_ids: list[str] = []
        duplicate_ids: list[str] = []
        dup_row_updates: dict[str, dict[str, Any]] = {}
        dup_ts_jobs: list[tuple[str, str, Any]] = []  # (dup_id, garmin_aid, start_date)
        new_jobs: list[tuple[str, dict[str, Any]]] = []
        seen_new_ids: set[str] = set()
        known_garmin_ids: list[str] = []
        stored_ts_ids: set[str] | None = (
            self.storage.activity_dataset_ids("timeseries")
            if hasattr(self.storage, "activity_dataset_ids")
            else None
        )

        for summary in summaries:
            activity_id = self._activity_id(summary)
            if not activity_id or activity_id in seen_new_ids:
                continue
            summary_norm = self._normalize_activity(summary)

            if activity_id in existing_ids:
                existing_row = existing_rows_by_id[activity_id]
                cur_state = state_map.get(activity_id)
                raw_detail = self._load_raw_activity(activity_id) if cur_state is None else None
                proposed, new_state = metadata_svc.compute_remote_reconciliation(
                    remote_name=str(summary_norm.get("name") or ""),
                    remote_description=str(summary_norm.get("description") or ""),
                    source=GARMIN_PROVIDER,
                    current_row=existing_row,
                    existing_state=cur_state,
                    raw_detail=raw_detail,
                )
                if new_state is not None:
                    state_updates[activity_id] = new_state
                    state_map[activity_id] = new_state
                if proposed:
                    remote_proposal_ids.append(activity_id)
                known_garmin_ids.append(activity_id)
                # Self-healing: download the series again when a known activity has lost it
                if (
                    stored_ts_ids is not None
                    and activity_id not in stored_ts_ids
                    and str(existing_row.get("hasTimeseries")).strip().lower() in {"true", "1", "1.0"}
                ):
                    LOGGER.warning("Timeseries of activity %s is missing; downloading it again", activity_id)
                    dup_ts_jobs.append((activity_id, activity_id, summary_norm.get("start_date")))
                continue

            summary_row = self._map_activity_row(
                summary_norm,
                athlete_id,
                False,
                self.config.data_dir / "raw" / GARMIN_PROVIDER / f"{activity_id}.json",
            )
            dup_id = match_index.find_duplicate(
                summary_row,
                extra_start_times=(summary_norm.get("start_date"), summary_norm.get("start_date_local")),
            )
            if dup_id is not None and dup_id != activity_id:
                duplicate_ids.append(activity_id)
                existing_row = existing_rows_by_id.get(dup_id) or {}
                cur_state = state_map.get(dup_id)
                proposed, new_state = metadata_svc.compute_remote_reconciliation(
                    remote_name=str(summary_norm.get("name") or ""),
                    remote_description=str(summary_norm.get("description") or ""),
                    source=GARMIN_PROVIDER,
                    current_row=existing_row,
                    existing_state=cur_state,
                )
                if new_state is not None:
                    state_updates[dup_id] = new_state
                    state_map[dup_id] = new_state
                if proposed:
                    remote_proposal_ids.append(dup_id)
                updates = merge_activity_row_updates(existing_row, summary_row)
                for protected in ("source", "rawJsonPath", "name", "description"):
                    updates.pop(protected, None)
                if updates:
                    dup_row_updates.setdefault(dup_id, {}).update(updates)
                if not self._timeseries_exists(dup_id):
                    dup_ts_jobs.append((dup_id, activity_id, summary_norm.get("start_date")))
                continue

            seen_new_ids.add(activity_id)
            match_index.add(summary_row)
            new_jobs.append((activity_id, summary))
        timings_ms["classify_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # Phase 3: Concurrent bounded HTTP fetches (5-6x faster than sequential)
        t0 = time.perf_counter()
        total_fetches = len(new_jobs) + len(dup_ts_jobs)
        fetched_new: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        fetched_dup_details: dict[str, tuple[dict[str, Any], Any]] = {}
        skipped_get_activity = 0

        def _fetch_one_new(item: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], dict[str, Any], bool]:
            aid, summ = item
            skipped = False
            if self._summary_needs_activity_fetch(summ):
                provider_act = client.get_activity(aid)
                if not isinstance(provider_act, dict):
                    raise RuntimeError(f"Garmin returned invalid activity data for {aid}")
                merged_summary = {**summ, **provider_act}
            else:
                merged_summary = dict(summ)
                skipped = True
            provider_details = client.get_activity_details(aid)
            if not isinstance(provider_details, dict):
                raise RuntimeError(f"Garmin returned invalid timeseries data for {aid}")
            laps = self._fetch_laps(client, aid)
            if laps is not None:
                merged_summary["laps"] = laps
            return aid, merged_summary, provider_details, skipped

        def _fetch_one_dup(item: tuple[str, str, Any]) -> tuple[str, dict[str, Any] | None, Any]:
            dup_id, garmin_aid, start_dt = item
            try:
                details = client.get_activity_details(garmin_aid)
                return dup_id, (details if isinstance(details, dict) else None), start_dt
            except Exception:
                LOGGER.warning("Could not enrich missing timeseries for duplicate %s", dup_id)
                return dup_id, None, start_dt

        workers = max(1, min(int(max_workers), total_fetches)) if total_fetches > 0 else 1
        completed_fetches = 0
        if total_fetches > 0:
            _report(0, total_fetches, "fetch", f"Téléchargement de {total_fetches} activité(s)...")
            if workers == 1:
                for item in new_jobs:
                    aid, merged_s, details, skipped = _fetch_one_new(item)
                    fetched_new[aid] = (merged_s, details)
                    if skipped:
                        skipped_get_activity += 1
                    completed_fetches += 1
                    _report(completed_fetches, total_fetches, "fetch", str(merged_s.get("activityName") or aid))
                for ditem in dup_ts_jobs:
                    dup_id, details, start_dt = _fetch_one_dup(ditem)
                    if details is not None:
                        fetched_dup_details[dup_id] = (details, start_dt)
                    completed_fetches += 1
                    _report(completed_fetches, total_fetches, "fetch", f"Enrichissement {dup_id}")
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_new = {pool.submit(_fetch_one_new, it): it[0] for it in new_jobs}
                    fut_dup = {pool.submit(_fetch_one_dup, it): it[0] for it in dup_ts_jobs}
                    all_futs = [*fut_new.keys(), *fut_dup.keys()]
                    for fut in concurrent.futures.as_completed(all_futs):
                        if fut in fut_new:
                            aid, merged_s, details, skipped = fut.result()
                            fetched_new[aid] = (merged_s, details)
                            if skipped:
                                skipped_get_activity += 1
                            lbl = str(merged_s.get("activityName") or aid)
                        else:
                            dup_id, details, start_dt = fut.result()
                            if details is not None:
                                fetched_dup_details[dup_id] = (details, start_dt)
                            lbl = f"Enrichissement {dup_id}"
                        completed_fetches += 1
                        _report(completed_fetches, total_fetches, "fetch", lbl)
        timings_ms["fetch_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # Phase 4: Single-batch persistence (raw JSONs + 1 Parquet/DuckDB timeseries batch + 1 activities write)
        t0 = time.perf_counter()
        _report(0, 1, "persist", "Sauvegarde dans DuckDB / Parquet...")
        imported_ids: list[str] = []
        imported_with_timeseries: list[str] = []
        new_rows: list[dict[str, Any]] = []
        ts_batch: dict[str, pd.DataFrame] = {}

        for activity_id, _ in new_jobs:
            merged_summary, provider_details = fetched_new[activity_id]
            normalized = self._normalize_activity(merged_summary)
            if "laps" in merged_summary:
                normalized["laps"] = merged_summary["laps"]
            raw_path = self._save_raw_activity(activity_id, normalized, provider_details)
            ts_df = self.build_timeseries_df(provider_details, normalized.get("start_date"))
            has_timeseries = not ts_df.empty
            if has_timeseries:
                ts_batch[activity_id] = ts_df
                imported_with_timeseries.append(activity_id)
            new_row = self._map_activity_row(normalized, athlete_id, has_timeseries, raw_path)
            new_rows.append(new_row)
            state_updates[activity_id] = {
                "localNameEdited": False,
                "localDescriptionEdited": False,
                "lastRemoteName": str(normalized.get("name") or "").strip(),
                "lastRemoteDescription": str(normalized.get("description") or "").strip(),
                "pendingRemoteName": "",
                "pendingRemoteDescription": "",
                "pendingSource": "",
            }
            imported_ids.append(activity_id)

        for dup_id, (details, start_dt) in fetched_dup_details.items():
            ts_df = self.build_timeseries_df(details, start_dt)
            if not ts_df.empty:
                ts_batch[dup_id] = ts_df
                dup_row_updates.setdefault(dup_id, {})["hasTimeseries"] = True
                imported_with_timeseries.append(dup_id)

        self._persist_timeseries_batch(ts_batch)
        self._batch_persist_activities(new_rows, dup_row_updates)
        metadata_svc.save_state_updates(state_updates)
        merged_ids = list(dup_row_updates.keys())
        timings_ms["persist_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # Phase 5: Fast metrics recomputation (parallel cache rebuild for bulk imports on DuckDBStore)
        t0 = time.perf_counter()
        touched_ids = list(dict.fromkeys([*imported_ids, *merged_ids]))
        if touched_ids:
            _report(0, 1, "metrics", f"Calcul des métriques ({len(touched_ids)} activité(s))...")
            metrics_svc = MetricsComputationService(self.storage, config=self.config)
            use_parallel_bulk = len(touched_ids) > 5 and hasattr(self.storage, "write_activity_dataset_batch")
            metrics_svc.recompute_for_activities(touched_ids, skip_hr_zones=use_parallel_bulk)
            if use_parallel_bulk:
                try:
                    from core.metrics.fast_rebuild import rebuild_cache_parallel

                    rebuild_cache_parallel(
                        self.storage,  # type: ignore[arg-type]
                        self.config,
                        athlete_id=athlete_id,
                        activity_ids=touched_ids,
                    )
                except Exception:
                    LOGGER.warning("Parallel bulk cache rebuild failed; falling back to HR zones backfill")
                    metrics_svc._ensure_hr_zones(sorted(touched_ids))
        # Activities imported before laps were supported, limited to the synced period
        backfilled_laps: list[str] = []
        if known_garmin_ids:
            try:
                backfilled_laps = self.backfill_laps(
                    athlete_id, known_garmin_ids, client=client, max_workers=max_workers
                )
            except Exception:
                LOGGER.exception("Lap backfill failed; activities were imported normally")
        timings_ms["metrics_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        timings_ms["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        _report(1, 1, "done", "Synchronisation terminée")

        unique_proposals = list(dict.fromkeys(remote_proposal_ids))
        self.last_sync_stats = {
            "days": days,
            "summaries_scanned": len(summaries),
            "downloaded_count": len(imported_ids),
            "merged_count": len(merged_ids),
            "duplicates_skipped": len(duplicate_ids),
            "remote_proposals_count": len(unique_proposals),
            "timeseries_count": len(imported_with_timeseries),
            "laps_backfilled": len(backfilled_laps),
            "invalid_date_count": invalid_date_count,
            "skipped_get_activity": skipped_get_activity,
            "workers_used": workers,
            "timings_ms": timings_ms,
            "downloaded_ids": imported_ids,
            "merged_ids": merged_ids,
            "duplicate_ids": duplicate_ids,
            "remote_proposal_ids": unique_proposals,
        }
        return imported_ids

    def _require_fernet(self) -> Any:
        fernet = self._try_fernet()
        if fernet is None:
            raise RuntimeError(
                "Set ENCRYPTION_KEY in the RunningManager .env file to encrypt Garmin tokens."
            )
        return fernet

    def _authenticated_client(self, mfa_code: str | None = None) -> GarminClient:
        fernet = self._require_fernet()
        token_file = self._encrypted_token_file()
        stored = self._load_stored_session(fernet)

        if stored is not None:
            domain = str(stored.get("domain") or self.config.garmin_domain)
            account_hint = str(stored.get("account_hint") or "")
            display_name = str(stored.get("display_name") or "")
            token_payload = str(stored.get("token_data") or stored.get("garth") or "")
            client = self.client_factory(is_cn=(domain == "garmin.cn"))
            try:
                client.login(token_payload)
                self._persist_encrypted_token(
                    client,
                    fernet,
                    token_file,
                    domain=domain,
                    account_hint=account_hint,
                    display_name=self._extract_display_name(client) or display_name,
                )
                return client
            except Exception as exc:
                LOGGER.warning("Stored Garmin token could not be reused: %s", exc)
                if not (self.config.garmin_email and self.config.garmin_password):
                    raise RuntimeError(
                        "La session Garmin a expiré ou a été refusée. Reconnectez-vous depuis l'interface."
                    ) from exc

        if not self.config.garmin_email or not self.config.garmin_password:
            raise RuntimeError("Connectez votre compte Garmin Connect directement depuis Settings → Intégrations.")
        if self.config.garmin_domain not in VALID_GARMIN_DOMAINS:
            raise RuntimeError("GARMIN_DOMAIN must be either garmin.com or garmin.cn.")

        client_options: dict[str, Any] = {
            "email": self.config.garmin_email,
            "password": self.config.garmin_password,
            "is_cn": self.config.garmin_domain == "garmin.cn",
        }
        if mfa_code:
            client_options["prompt_mfa"] = lambda: mfa_code
        client = self.client_factory(**client_options)
        client.login()
        self._persist_encrypted_token(
            client,
            fernet,
            token_file,
            domain=self.config.garmin_domain,
            account_hint=redact(self.config.garmin_email),
            display_name=self._extract_display_name(client),
        )
        return client

    def _encrypted_token_file(self) -> Path:
        token_store = self.config.garmin_token_store or (self.config.data_dir / "garmin_tokens")
        if token_store.suffix == ".enc":
            return token_store
        return token_store / "garmin_tokens.enc"

    def _load_stored_session(self, fernet: Any) -> dict[str, Any] | None:
        token_file = self._encrypted_token_file()
        if not token_file.exists():
            return None
        try:
            raw = token_file.read_text(encoding="utf-8").strip()
            if not raw:
                return None
            decrypted = decrypt_text(fernet, raw)
            if not decrypted:
                return None
        except Exception:
            return None

        try:
            parsed = json.loads(decrypted)
            if isinstance(parsed, dict) and parsed.get("v") == 2 and (parsed.get("token_data") or parsed.get("garth")):
                return parsed
        except (TypeError, ValueError):
            pass

        # Backward compatibility with legacy v1 raw token file
        return {
            "v": 1,
            "token_data": decrypted,
            "garth": decrypted,
            "domain": self.config.garmin_domain,
            "account_hint": "",
            "display_name": "",
        }

    @staticmethod
    def _extract_display_name(client: Any) -> str:
        for attr in ("full_name", "display_name"):
            val = getattr(client, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    @staticmethod
    def _dump_client_tokens(client: Any) -> str:
        """Extract serialized session tokens from garminconnect >=0.3 (.client) or legacy (.garth)."""
        inner = getattr(client, "client", None)
        if inner is not None and hasattr(inner, "dumps"):
            payload = inner.dumps()
            if isinstance(payload, str) and payload:
                return payload
        garth = getattr(client, "garth", None)
        if garth is not None and hasattr(garth, "dumps"):
            payload = garth.dumps()
            if isinstance(payload, str) and payload:
                return payload
        return ""

    @classmethod
    def _persist_encrypted_token(
        cls,
        client: GarminClient,
        fernet: Any,
        token_file: Path,
        *,
        domain: str = "garmin.com",
        account_hint: str = "",
        display_name: str = "",
    ) -> bool:
        payload = cls._dump_client_tokens(client)
        if not payload:
            return False
        envelope = {
            "v": 2,
            "token_data": payload,
            "garth": payload,
            "domain": domain,
            "account_hint": account_hint,
            "display_name": display_name,
        }
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(encrypt_text(fernet, json.dumps(envelope)), encoding="utf-8")
        try:
            token_file.chmod(0o600)
        except OSError:
            pass
        return True

    def _timeseries_exists(self, activity_id: str) -> bool:
        if hasattr(self.storage, "read_activity_dataset"):
            try:
                ds = self.storage.read_activity_dataset("timeseries", str(activity_id))
                if ds is not None and not ds.empty:
                    return True
            except Exception:
                pass
        path = self.config.timeseries_dir / f"{activity_id}.csv"
        return path.exists() and path.stat().st_size > 0

    def _existing_activity_ids(self) -> set[str]:
        activities_df = self.activities.list()
        if activities_df.empty or "activityId" not in activities_df.columns:
            return set()
        return set(activities_df["activityId"].dropna().astype(str))

    def _load_raw_activity(self, activity_id: str) -> dict[str, Any] | None:
        path = self._raw_activity_path(activity_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _save_raw_activity(
        self,
        activity_id: str,
        normalized: dict[str, Any],
        provider_details: dict[str, Any],
    ) -> Path:
        path = self._raw_activity_path(activity_id)
        payload = {
            **normalized,
            "garminActivityDetails": provider_details,
        }
        return write_json_atomic(path, payload)

    @staticmethod
    def _activity_id(activity: dict[str, Any]) -> str:
        value = activity.get("activityId") or activity.get("activity_id") or activity.get("id")
        try:
            activity_id = int(value)
        except (TypeError, ValueError):
            return ""
        return str(activity_id) if activity_id > 0 else ""

    @classmethod
    def _activity_datetime(cls, activity: dict[str, Any]) -> dt.datetime | None:
        return cls._parse_datetime(
            activity.get("startTimeGMT") or activity.get("startTime") or activity.get("startTimeLocal")
        )

    @staticmethod
    def _parse_datetime(value: Any) -> dt.datetime | None:
        if isinstance(value, dt.datetime):
            parsed = value
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            timestamp = float(value)
            if abs(timestamp) > 100_000_000_000_000:
                timestamp /= 1_000_000
            elif abs(timestamp) > 100_000_000_000:
                timestamp /= 1_000
            try:
                parsed = dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc)
            except (OverflowError, OSError, ValueError):
                return None
        elif isinstance(value, str) and value.strip():
            try:
                parsed = dt.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            except ValueError:
                return None
        else:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)

    @classmethod
    def _sample_datetime(
        cls,
        value: Any,
        base_time: dt.datetime | None,
    ) -> dt.datetime | None:
        if isinstance(value, str):
            parsed = cls._parse_datetime(value)
            if parsed is not None:
                return parsed
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            timestamp = float(value)
            if abs(timestamp) > 100_000_000_000_000:
                timestamp /= 1_000_000
                try:
                    return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc)
                except (OverflowError, OSError, ValueError):
                    return None
            if abs(timestamp) > 100_000_000_000:
                timestamp /= 1_000
                try:
                    return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc)
                except (OverflowError, OSError, ValueError):
                    return None
            if timestamp > 1_000_000_000:
                try:
                    return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc)
                except (OverflowError, OSError, ValueError):
                    return None
            if base_time is not None:
                return base_time + dt.timedelta(seconds=timestamp)
        return None

    @staticmethod
    def _metric_value(
        values: list[Any],
        metric_indexes: dict[str, int],
        key: str,
    ) -> float | None:
        index = metric_indexes.get(key)
        if index is None or index >= len(values):
            return None
        try:
            number = float(values[index])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        if key in {"directHeartRate", "directSpeed", "directRunCadence", "directCadence"} and number < 0:
            return None
        return number

    @classmethod
    def _first_metric_value(
        cls,
        values: list[Any],
        metric_indexes: dict[str, int],
        *keys: str,
    ) -> float | None:
        for key in keys:
            value = cls._metric_value(values, metric_indexes, key)
            if value is not None:
                return value
        return None

    @classmethod
    def _normalize_activity(cls, activity: dict[str, Any]) -> dict[str, Any]:
        activity_type = activity.get("activityTypeDTO")
        type_key = activity_type.get("typeKey") if isinstance(activity_type, dict) else None
        raw_sport = str(type_key or activity.get("sportType") or activity.get("activityType") or "")
        normalized_sport = cls._normalize_sport_type(raw_sport)
        distance = cls._first_number(activity, "distance", "distanceInMeters")
        elevation = cls._first_number(activity, "elevationGain", "totalElevationGain", "total_elevation_gain")
        elapsed = cls._first_number(activity, "duration", "elapsed_time")
        moving = cls._first_number(activity, "movingDuration", "moving_time")
        local_start = activity.get("startTimeLocal") or activity.get("start_date_local")
        gmt_start = activity.get("startTimeGMT") or activity.get("start_date") or local_start
        average_hr = cls._first_number(activity, "averageHR", "averageHeartRate", "average_heartrate")
        max_hr = cls._first_number(activity, "maxHR", "maxHeartRate", "max_heartrate")
        name = activity.get("activityName") or activity.get("name") or ""
        description = activity.get("description") or ""

        return {
            "id": cls._activity_id(activity),
            "name": str(name),
            "description": str(description),
            "sport_type": normalized_sport,
            "start_date": gmt_start,
            "start_date_local": local_start,
            "distance": distance,
            "elapsed_time": elapsed,
            "moving_time": moving if moving is not None else elapsed,
            "total_elevation_gain": elevation,
            "average_heartrate": average_hr,
            "max_heartrate": max_hr,
            "map": {},
        }

    @staticmethod
    def _first_number(activity: dict[str, Any], *keys: str) -> float | None:
        for key in keys:
            value = activity.get(key)
            if value is None or value == "":
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                return number
        return None

    @staticmethod
    def _normalize_sport_type(value: str) -> str:
        from core.sports import normalize_sport_type

        return normalize_sport_type(value)

    def _map_activity_row(
        self,
        activity: dict[str, Any],
        athlete_id: str,
        has_timeseries: bool,
        raw_path: Path,
    ) -> dict[str, Any]:
        distance_m = activity.get("distance")
        return {
            "activityId": str(activity["id"]),
            "athleteId": athlete_id,
            "source": GARMIN_PROVIDER,
            "sportType": activity.get("sport_type", ""),
            "name": activity.get("name", ""),
            "description": activity.get("description", ""),
            "startTime": activity.get("start_date_local") or activity.get("start_date"),
            "distanceKm": float(distance_m) / 1000 if distance_m is not None else None,
            "elapsedSec": activity.get("elapsed_time"),
            "movingSec": activity.get("moving_time"),
            "ascentM": activity.get("total_elevation_gain"),
            "avgHr": activity.get("average_heartrate"),
            "maxHr": activity.get("max_heartrate"),
            "hasTimeseries": has_timeseries,
            "polyline": None,
            "rawJsonPath": self._relative_to_data_dir(raw_path),
        }

    def _relative_to_data_dir(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.config.data_dir))
        except ValueError:
            return str(path)
