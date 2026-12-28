"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Python API integration for importing Garmin Connect activities.
Supports direct in-UI login (with optional 2-step MFA), Fernet-encrypted token
persistence (passwords are never stored), disconnect, and incremental sync.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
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
from services.metrics_service import MetricsComputationService
from utils.config import Config, redact
from utils.crypto import decrypt_text, encrypt_text, get_fernet

LOGGER = logging.getLogger(__name__)
GARMIN_PROVIDER = "garmin"
PAGE_SIZE = 100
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

    @property
    def has_encryption_key(self) -> bool:
        return get_fernet(self.config.encryption_key) is not None

    @property
    def is_connected(self) -> bool:
        return self.connection_info().connected

    @property
    def is_ready(self) -> bool:
        return self.is_connected or bool(self.config.garmin_email and self.config.garmin_password)

    def connection_info(self) -> GarminConnectionInfo:
        """Return status and non-secret metadata for the stored encrypted Garmin session."""
        fernet = get_fernet(self.config.encryption_key)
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

    def sync_last_n_days(self, athlete_id: str, days: int, mfa_code: str | None = None) -> list[str]:
        """Fetch new activities from Garmin and recompute RunningManager metrics."""
        if not athlete_id.strip():
            raise ValueError("athlete_id must not be empty")
        if days <= 0:
            raise ValueError("days must be positive")

        client = self._authenticated_client(mfa_code)
        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
        existing_ids = self._existing_activity_ids()
        match_index = ActivityMatchIndex(self.activities.list(athleteId=athlete_id))
        metadata_svc = ActivityMetadataService(self.storage)
        imported_ids: list[str] = []
        merged_ids: list[str] = []
        duplicate_ids: list[str] = []
        remote_proposal_ids: list[str] = []
        imported_with_timeseries: list[str] = []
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

                activity_id = self._activity_id(summary)
                if not activity_id:
                    continue

                summary_norm = self._normalize_activity(summary)
                if activity_id in existing_ids:
                    existing_row = self.activities.get(activity_id) or {}
                    raw_detail = self._load_raw_activity(activity_id)
                    if metadata_svc.reconcile_remote_metadata(
                        activity_id,
                        remote_name=str(summary_norm.get("name") or ""),
                        remote_description=str(summary_norm.get("description") or ""),
                        source=GARMIN_PROVIDER,
                        current_row=existing_row,
                        raw_detail=raw_detail,
                    ):
                        remote_proposal_ids.append(activity_id)
                    continue

                # Cross-provider duplicate guard (e.g., workout already imported from Strava)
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
                    existing_row = self.activities.get(dup_id) or {}
                    if metadata_svc.reconcile_remote_metadata(
                        dup_id,
                        remote_name=str(summary_norm.get("name") or ""),
                        remote_description=str(summary_norm.get("description") or ""),
                        source=GARMIN_PROVIDER,
                        current_row=existing_row,
                    ):
                        remote_proposal_ids.append(dup_id)
                    updates = merge_activity_row_updates(existing_row, summary_row)
                    updates.pop("source", None)
                    updates.pop("rawJsonPath", None)
                    updates.pop("name", None)
                    updates.pop("description", None)
                    if not self._timeseries_exists(dup_id):
                        try:
                            provider_details = client.get_activity_details(activity_id)
                            if isinstance(provider_details, dict) and self._save_timeseries(
                                dup_id, provider_details, summary_norm.get("start_date")
                            ):
                                updates["hasTimeseries"] = True
                                imported_with_timeseries.append(dup_id)
                        except Exception:
                            LOGGER.warning("Could not enrich missing timeseries for duplicate %s", dup_id)
                    if updates:
                        self.activities.update(dup_id, updates)
                        merged_ids.append(dup_id)
                    continue

                provider_activity = client.get_activity(activity_id)
                if not isinstance(provider_activity, dict):
                    raise RuntimeError(f"Garmin returned invalid activity data for {activity_id}")
                activity_summary = {**summary, **provider_activity}
                provider_details = client.get_activity_details(activity_id)
                if not isinstance(provider_details, dict):
                    raise RuntimeError(f"Garmin returned invalid timeseries data for {activity_id}")

                normalized = self._normalize_activity(activity_summary)
                raw_path = self._save_raw_activity(activity_id, normalized, provider_details)
                has_timeseries = self._save_timeseries(
                    activity_id,
                    provider_details,
                    normalized.get("start_date"),
                )
                new_row = self._map_activity_row(
                    normalized,
                    athlete_id,
                    has_timeseries,
                    raw_path,
                )
                self.activities.create(new_row)
                metadata_svc.record_remote_baseline(
                    activity_id,
                    remote_name=str(normalized.get("name") or ""),
                    remote_description=str(normalized.get("description") or ""),
                    source=GARMIN_PROVIDER,
                )
                existing_ids.add(activity_id)
                match_index.add(new_row)
                imported_ids.append(activity_id)
                if has_timeseries:
                    imported_with_timeseries.append(activity_id)

            offset += len(page)
            if len(page) < PAGE_SIZE or reached_cutoff:
                break

        touched_ids = list(dict.fromkeys([*imported_ids, *merged_ids]))
        if touched_ids:
            MetricsComputationService(self.storage, config=self.config).recompute_for_activities(touched_ids)

        unique_proposals = list(dict.fromkeys(remote_proposal_ids))
        self.last_sync_stats = {
            "days": days,
            "downloaded_count": len(imported_ids),
            "merged_count": len(merged_ids),
            "duplicates_skipped": len(duplicate_ids),
            "remote_proposals_count": len(unique_proposals),
            "timeseries_count": len(imported_with_timeseries),
            "invalid_date_count": invalid_date_count,
            "downloaded_ids": imported_ids,
            "merged_ids": merged_ids,
            "duplicate_ids": duplicate_ids,
            "remote_proposal_ids": unique_proposals,
        }
        return imported_ids

    def _require_fernet(self) -> Any:
        fernet = get_fernet(self.config.encryption_key)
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
        path = self.config.data_dir / "raw" / GARMIN_PROVIDER / f"{activity_id}.json"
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
        raw_dir = self.config.data_dir / "raw" / GARMIN_PROVIDER
        raw_dir.mkdir(parents=True, exist_ok=True)
        path = raw_dir / f"{activity_id}.json"
        payload = {
            **normalized,
            "garminActivityDetails": provider_details,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def _save_timeseries(
        self,
        activity_id: str,
        details: dict[str, Any],
        start_time: Any,
    ) -> bool:
        descriptors = details.get("metricDescriptors")
        detail_metrics = details.get("activityDetailMetrics")
        if not isinstance(descriptors, list) or not isinstance(detail_metrics, list):
            return False

        metric_indexes = {
            str(descriptor.get("key")): index
            for index, descriptor in enumerate(descriptors)
            if isinstance(descriptor, dict) and descriptor.get("key")
        }
        timestamp_index = metric_indexes.get("directTimestamp")
        if timestamp_index is None:
            return False

        base_time = self._parse_datetime(start_time)
        rows: list[dict[str, Any]] = []
        for sample in detail_metrics:
            if not isinstance(sample, dict) or not isinstance(sample.get("metrics"), list):
                continue
            values = sample["metrics"]
            if timestamp_index >= len(values):
                continue
            timestamp = self._sample_datetime(values[timestamp_index], base_time)
            if timestamp is None:
                continue

            speed = self._metric_value(values, metric_indexes, "directSpeed")
            rows.append(
                {
                    "timestamp": timestamp.isoformat(),
                    "hr": self._metric_value(values, metric_indexes, "directHeartRate"),
                    "paceKmh": speed * 3.6 if speed is not None else None,
                    "elevationM": self._metric_value(values, metric_indexes, "directElevation"),
                    "cadence": self._first_metric_value(
                        values,
                        metric_indexes,
                        "directRunCadence",
                        "directCadence",
                    ),
                    "lat": self._metric_value(values, metric_indexes, "directLatitude"),
                    "lon": self._metric_value(values, metric_indexes, "directLongitude"),
                }
            )

        if not rows:
            return False
        ts_df = pd.DataFrame(rows)
        if hasattr(self.storage, "write_activity_dataset"):
            self.storage.write_activity_dataset("timeseries", activity_id, ts_df)
        else:
            path = self.config.timeseries_dir / f"{activity_id}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            ts_df.to_csv(path, index=False)
        return True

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
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        categories = {
            "running": "RUN",
            "run": "RUN",
            "trail_running": "TRAIL_RUN",
            "trail_run": "TRAIL_RUN",
            "hiking": "HIKE",
            "walking": "HIKE",
            "cycling": "RIDE",
            "road_biking": "RIDE",
            "mountain_biking": "RIDE",
            "cross_country_skiing": "BACKCOUNTRY_SKI",
            "backcountry_skiing": "BACKCOUNTRY_SKI",
        }
        return categories.get(key, value.strip().upper())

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
