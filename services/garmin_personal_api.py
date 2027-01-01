"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Official Garmin Connect Personal API (experimental/alternative integration).

Supports:
- Passwordless 1-key connection via Garmin Personal API Key (exchanged for a 24h JWT Bearer token)
- Fernet-encrypted credential + JWT cache persistence (mode 0600, never exported in portable CSVs)
- Full 26-endpoint coverage: activities (summary, detail, workouts, original FIT ZIP download)
  and all 21 health/biometrics/profile/nutrition/women's health endpoints with automatic date chunking
- Merge-safe activity ingestion into RunningManager's DuckDB/Parquet pipeline (FIT -> timeseries)
- Dual persistence for health data: normalized `garmin_personal_daily` table + lossless JSON archive
"""

from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import datetime as dt
import email.utils
import hashlib
import io
import json
import logging
import math
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pandas as pd
import requests

from core.ingestion.dedup import ActivityMatchIndex
from core.ingestion.merge import merge_activity_row_updates
from core.ingestion.metadata import ActivityMetadataService
from core.ingestion.track_parser import parse_strava_track_file
from persistence.csv_storage import CsvStorage
from persistence.repositories import ActivitiesRepo, GarminPersonalDailyRepo
from services.activity_datasets import ActivityDatasets
from services.garmin_import_api import GARMIN_PROVIDER, GarminImportService
from services.garmin_original_files import GarminOriginalFiles, read_laps
from services.lap_metrics_service import LapMetricsService
from services.metrics_service import MetricsComputationService
from utils.config import Config, redact
from utils.crypto import decrypt_text, encrypt_text, get_fernet
from utils.helpers import write_json_atomic

LOGGER = logging.getLogger(__name__)

PERSONAL_API_TOKEN_PATH = "/personalapitoken-service/personal-api/personal-api-key/token"
PERSONAL_API_HOSTS: dict[str, str] = {
    "garmin.com": "https://personal.connectapi.garmin.com",
    "garmin.cn": "https://personal.connectapi.garmin.cn",
}
PERSONAL_API_PORTAL_URLS: dict[str, str] = {
    "garmin.com": "https://connect.garmin.com/app/settings/personalApiToken",
    "garmin.cn": "https://connect.garmin.cn/app/settings/personalApiToken",
}
VALID_PERSONAL_DOMAINS = frozenset(PERSONAL_API_HOSTS.keys())
DEFAULT_TIMEOUT_SECONDS = 30.0
TOKEN_REFRESH_BUFFER_SECONDS = 3600.0
MAX_RETRY_AFTER_SECONDS = 65.0
RATE_LIMIT_MARGIN_SECONDS = 0.5
DEFAULT_PAGE_SIZE = 100
DEFAULT_WORKERS = 3
DEFAULT_DETAIL_DAYS_CAP = 14
_TRACK_EXTENSIONS = (".fit", ".fit.gz", ".gpx", ".gpx.gz", ".tcx", ".tcx.gz")

# Default opt-out endpoints (high-noise / slow / rarely used for trail running)
DEFAULT_DISABLED_ENDPOINTS: frozenset[str] = frozenset(
    {
        "food_logs",
        "menstrual_cycle_summary",
        "menstrual_cycle_day_view",
        "weight_goals",
    }
)

# Official Garmin Personal API date window limits (days per request, inclusive)
ENDPOINT_MAX_WINDOW_DAYS: dict[str, int] = {
    "daily_summaries": 365,
    "steps": 28,
    "stress": 28,
    "hydration": 28,
    "sleep_summaries": 31,
    "body_battery": 31,
    "hrv_summaries": 31,
    "vo2_max": 31,
    "weight_measurements": 364,
    "weight_goals": 364,
    "wellness_activity_summaries": 31,
}

# Human-readable French catalog of all 26 official Personal API GET endpoints
ENDPOINT_CATALOG: tuple[dict[str, str], ...] = (
    # Account & reference (3)
    {
        "id": "profile_settings",
        "category": "Profil",
        "label": "Réglages profil",
        "path": "/userprofile-service/userprofile/settings",
    },
    {
        "id": "heart_rate_zones",
        "category": "Biométrie",
        "label": "Zones de FC",
        "path": "/biometric-service/heartRateZones/v2",
    },
    {
        "id": "activity_types",
        "category": "Référentiel",
        "label": "Types d'activités",
        "path": "/activity-service/activity/activityTypes/simple",
    },
    # Activities (4)
    {
        "id": "activities_search",
        "category": "Activités",
        "label": "Liste d'activités",
        "path": "/activitylist-service/activities/search/activities",
    },
    {
        "id": "activity_detail",
        "category": "Activités",
        "label": "Détails JSON d'activités",
        "path": "/activity-service/activity/{id}",
    },
    {
        "id": "activity_workouts",
        "category": "Activités",
        "label": "Séances structurées liées",
        "path": "/activity-service/activity/{id}/workouts",
    },
    {
        "id": "activity_download",
        "category": "Activités",
        "label": "Fichiers FIT originaux (ZIP)",
        "path": "/download-service/files/activity/{id}",
    },
    # Range health/wellness (11)
    {
        "id": "daily_summaries",
        "category": "Santé (plage)",
        "label": "Résumés journaliers v2",
        "path": "/usersummary-service/v2/dailysummaries",
    },
    {
        "id": "steps",
        "category": "Santé (plage)",
        "label": "Pas journaliers",
        "path": "/usersummary-service/stats/steps/daily/{start}/{end}",
    },
    {
        "id": "stress",
        "category": "Santé (plage)",
        "label": "Stress journalier",
        "path": "/usersummary-service/stats/stress/daily/{start}/{end}",
    },
    {
        "id": "hydration",
        "category": "Santé (plage)",
        "label": "Hydratation journalière",
        "path": "/usersummary-service/stats/hydration/daily/{start}/{end}",
    },
    {
        "id": "sleep_summaries",
        "category": "Santé (plage)",
        "label": "Résumés sommeil",
        "path": "/sleep-service/sleep/dailySleepSummariesByDate",
    },
    {
        "id": "body_battery",
        "category": "Santé (plage)",
        "label": "Body Battery",
        "path": "/wellness-service/wellness/bodyBattery/reports/daily",
    },
    {
        "id": "hrv_summaries",
        "category": "Santé (plage)",
        "label": "HRV / VFC (résumés)",
        "path": "/hrv-service/hrv/daily/{start}/{end}",
    },
    {
        "id": "vo2_max",
        "category": "Performance",
        "label": "VO2max journalière",
        "path": "/metrics-service/metrics/maxmet/daily/{start}/{end}",
    },
    {
        "id": "weight_measurements",
        "category": "Biométrie",
        "label": "Mesures de poids",
        "path": "/weight-service/weight/range/{start}/{end}",
    },
    {
        "id": "weight_goals",
        "category": "Biométrie",
        "label": "Objectifs de poids",
        "path": "/goal-service/goal/user/effective/weightgoal/{start}/{end}",
    },
    {
        "id": "wellness_activity_summaries",
        "category": "Santé (plage)",
        "label": "Activités bien-être",
        "path": "/wellnessactivity-service/activity/summary/range/{start}/{end}",
    },
    # Per-day detailed health/wellness (8)
    {
        "id": "daily_sleep",
        "category": "Détail / jour",
        "label": "Sommeil détaillé (phases)",
        "path": "/sleep-service/sleep/dailySleep",
    },
    {
        "id": "daily_heart_rate",
        "category": "Détail / jour",
        "label": "FC intraday journalière",
        "path": "/wellness-service/wellness/dailyHeartRate",
    },
    {
        "id": "daily_hrv",
        "category": "Détail / jour",
        "label": "HRV nocturne détaillée",
        "path": "/hrv-service/hrv/{date}",
    },
    {
        "id": "fitness_age",
        "category": "Détail / jour",
        "label": "Âge physiologique",
        "path": "/fitnessage-service/fitnessage/v2/{date}",
    },
    {
        "id": "daily_spo2",
        "category": "Détail / jour",
        "label": "SpO2 & acclimatation",
        "path": "/wellness-service/wellness/daily/spo2acclimation/{date}",
    },
    {
        "id": "food_logs",
        "category": "Détail / jour",
        "label": "Journal nutritionnel",
        "path": "/nutrition-service/food/logs/{date}",
    },
    {
        "id": "menstrual_cycle_summary",
        "category": "Détail / jour",
        "label": "Cycle menstruel (résumé)",
        "path": "/periodichealth-service/menstrualcycle/summary/{date}",
    },
    {
        "id": "menstrual_cycle_day_view",
        "category": "Détail / jour",
        "label": "Cycle menstruel (vue jour)",
        "path": "/periodichealth-service/menstrualcycle/dayview/{date}",
    },
)


class GarminPersonalApiError(RuntimeError):
    """Base error raised by the Garmin Connect Personal API integration."""


class GarminPersonalHttpError(GarminPersonalApiError):
    """HTTP error returned by Garmin Connect Personal API (never embeds secrets)."""

    def __init__(self, status_code: int, method: str, path: str, detail: str = "") -> None:
        self.status_code = int(status_code)
        self.method = method
        self.path = path
        self.detail = detail[:300]
        msg = f"Garmin Personal API {method} {path} -> HTTP {self.status_code}"
        if self.detail:
            msg = f"{msg}: {self.detail}"
        super().__init__(msg)


@dataclass(frozen=True)
class BearerToken:
    """Short-lived (24h) JWT exchanged from a Personal API key."""

    access_token: str = field(repr=False)
    expires_at: float

    def is_fresh(self, now: float | None = None, buffer_sec: float = TOKEN_REFRESH_BUFFER_SECONDS) -> bool:
        ref = time.time() if now is None else now
        return (self.expires_at - ref) > buffer_sec


@dataclass(frozen=True)
class GarminPersonalConnectionInfo:
    """Non-secret metadata describing the active Personal API connection."""

    connected: bool
    domain: str = "garmin.com"
    key_hint: str = ""
    display_name: str = ""
    token_expires_at: float | None = None
    source: str = ""  # "encrypted_store" | "env"


@dataclass(frozen=True)
class EndpointSyncOutcome:
    """Per-endpoint status recorded during a full Personal API sync."""

    endpoint_id: str
    category: str
    label: str
    status: str  # "ok" | "empty" | "skipped" | "error"
    items: int = 0
    requests_made: int = 0
    duration_ms: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint_id": self.endpoint_id,
            "category": self.category,
            "label": self.label,
            "status": self.status,
            "items": self.items,
            "requests_made": self.requests_made,
            "duration_ms": round(self.duration_ms, 1),
            "detail": self.detail,
        }


def validate_personal_api_key(raw_key: str) -> str:
    """Validate and clean a Garmin Personal API key without ever logging it."""
    if not isinstance(raw_key, str):
        raise ValueError("La clé Personal API Garmin doit être une chaîne de caractères.")
    key = raw_key.strip()
    if not key:
        raise ValueError("Collez votre clé Personal API Garmin.")
    if any(ch.isspace() for ch in key):
        raise ValueError("La clé Personal API Garmin ne doit pas contenir d'espaces ou de sauts de ligne.")
    if len(key) < 8:
        raise ValueError("La clé Personal API Garmin semble trop courte (au moins 8 caractères attendus).")
    return key


def key_fingerprint(base_url: str, api_key: str) -> str:
    """Return a non-reversible SHA-256 fingerprint binding a token to its host + key."""
    return hashlib.sha256(f"{base_url.rstrip('/')}\0{api_key}".encode("utf-8")).hexdigest()


def decode_jwt_expiration(access_token: str) -> float:
    """Extract the `exp` UNIX timestamp from a JWT payload without verifying its signature."""
    try:
        parts = access_token.split(".")
        if len(parts) < 2:
            raise ValueError("Invalid JWT segments")
        encoded = parts[1]
        padded = encoded + "=" * (-len(encoded) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        exp = float(payload["exp"])
        if not math.isfinite(exp) or exp <= 0:
            raise ValueError("Invalid exp claim")
        return exp
    except Exception as exc:
        raise GarminPersonalApiError(
            "Le serveur Garmin n'a pas renvoyé un jeton JWT valide avec date d'expiration (`exp`)."
        ) from exc


def iter_date_chunks(start_date: dt.date, end_date: dt.date, max_window_days: int) -> list[tuple[dt.date, dt.date]]:
    """Split an inclusive [start_date, end_date] range into inclusive chunks <= max_window_days."""
    if max_window_days <= 0:
        raise ValueError("max_window_days must be positive")
    if end_date < start_date:
        return []
    chunks: list[tuple[dt.date, dt.date]] = []
    cursor = start_date
    step = dt.timedelta(days=max_window_days - 1)
    while cursor <= end_date:
        chunk_end = min(end_date, cursor + step)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + dt.timedelta(days=1)
    return chunks


def _iso(value: str | dt.date) -> str:
    return value.isoformat() if isinstance(value, dt.date) else str(value)


def _finite_float(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _first_finite(mapping: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in mapping:
            num = _finite_float(mapping.get(key))
            if num is not None:
                return num
    return None


def _extract_calendar_date(entry: Mapping[str, Any]) -> str | None:
    for key in ("calendarDate", "date", "summaryDate", "startDate", "forDate", "day"):
        val = entry.get(key)
        if isinstance(val, str) and len(val.strip()) >= 10:
            candidate = val.strip()[:10]
            try:
                dt.date.fromisoformat(candidate)
                return candidate
            except ValueError:
                continue
    for key in ("startTimestampGMT", "startTimeGMT", "timestampGMT", "date"):
        val = entry.get(key)
        parsed = GarminImportService._parse_datetime(val)
        if parsed is not None:
            return parsed.date().isoformat()
    return None


def parse_retry_after_seconds(
    headers: Mapping[str, Any] | None,
    *,
    now: float | None = None,
) -> tuple[float | None, str]:
    """Parse HTTP `Retry-After` (delta-seconds or RFC 7231 HTTP-date) case-insensitively."""
    if not headers:
        return None, ""
    raw_val: Any = None
    for k, v in headers.items():
        if str(k).lower() == "retry-after":
            raw_val = v
            break
    if raw_val is None:
        return None, ""
    raw_str = str(raw_val).strip()
    if not raw_str:
        return None, ""

    seconds = _finite_float(raw_str)
    if seconds is not None:
        return max(0.0, seconds), raw_str

    try:
        parsed_dt = email.utils.parsedate_to_datetime(raw_str)
        if parsed_dt is not None:
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=dt.timezone.utc)
            ref = time.time() if now is None else float(now)
            return max(0.0, parsed_dt.timestamp() - ref), raw_str
    except (TypeError, ValueError, OverflowError):
        pass
    return None, raw_str


class GarminPersonalApiClient:
    """Native HTTP client covering all 26 official Garmin Connect Personal API GET endpoints."""

    def __init__(
        self,
        api_key: str,
        *,
        domain: str = "garmin.com",
        base_url: str | None = None,
        bearer_token: BearerToken | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        session: requests.Session | None = None,
        clock: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_token_refreshed: Callable[[BearerToken], None] | None = None,
        on_rate_limit: Callable[[str, float, str], None] | None = None,
        max_retries: int = 3,
    ) -> None:
        clean_domain = (domain or "garmin.com").strip().lower()
        if base_url is None and clean_domain not in VALID_PERSONAL_DOMAINS:
            raise ValueError("Le domaine Garmin doit être garmin.com ou garmin.cn.")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.api_key = validate_personal_api_key(api_key)
        self.domain = clean_domain
        self.base_url = (base_url or PERSONAL_API_HOSTS[clean_domain]).rstrip("/")
        self.timeout = float(timeout)
        self._session = session or requests.Session()
        self._owns_session = session is None
        self._clock = clock
        self._sleep = sleep_fn
        self._on_token_refreshed = on_token_refreshed
        self.on_rate_limit = on_rate_limit
        self._max_retries = max(0, int(max_retries))
        self._token: BearerToken | None = bearer_token
        self._rate_limit_lock = threading.Lock()
        self._rate_limit_until: float = 0.0
        self.http_stats: dict[str, Any] = {
            "total_requests": 0,
            "status_counts": {},
            "rate_limit_hits": 0,
            "retries": 0,
            "total_wait_seconds": 0.0,
            "last_retry_after_seconds": None,
            "rate_limit_headers": {},
        }

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

    def __enter__(self) -> GarminPersonalApiClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def current_token(self) -> BearerToken | None:
        return self._token

    def ensure_token(self, *, force_refresh: bool = False) -> BearerToken:
        """Return a valid bearer token, exchanging the Personal API key when needed."""
        if not force_refresh and self._token is not None and self._token.is_fresh(self._clock()):
            return self._token
        url = f"{self.base_url}{PERSONAL_API_TOKEN_PATH}"
        LOGGER.info("Garmin Personal API token exchange POST %s", PERSONAL_API_TOKEN_PATH)
        try:
            response = self._session.post(
                url,
                headers={"Accept": "*/*", "Authorization": f"ApiKey {self.api_key}"},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise GarminPersonalApiError(f"Erreur réseau lors de l'échange de clé Garmin : {exc}") from exc

        if response.status_code in (401, 403):
            raise GarminPersonalHttpError(
                response.status_code,
                "POST",
                PERSONAL_API_TOKEN_PATH,
                "Clé Personal API refusée, expirée ou révoquée.",
            )
        if not response.ok:
            raise GarminPersonalHttpError(
                response.status_code,
                "POST",
                PERSONAL_API_TOKEN_PATH,
                response.text.strip(),
            )

        raw_jwt = (response.text or "").strip()
        if not raw_jwt:
            raise GarminPersonalApiError("Réponse vide du serveur de jeton Garmin Personal API.")
        token = BearerToken(access_token=raw_jwt, expires_at=decode_jwt_expiration(raw_jwt))
        self._token = token
        if self._on_token_refreshed is not None:
            try:
                self._on_token_refreshed(token)
            except Exception:
                LOGGER.warning("Could not persist refreshed Garmin Personal API JWT")
        return token

    def _wait_for_shared_rate_limit(self) -> None:
        """Pause if another concurrent worker thread triggered a Garmin 429 cooldown."""
        with self._rate_limit_lock:
            until = self._rate_limit_until
        remaining = until - self._clock()
        if remaining > 0:
            self._sleep(remaining)

    def _request_raw(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        accept: str = "application/json",
    ) -> requests.Response:
        token = self.ensure_token(force_refresh=False)
        url = f"{self.base_url}{path}"
        retried_auth = False
        skip_shared_wait = False

        for attempt in range(self._max_retries + 2):
            if not skip_shared_wait:
                self._wait_for_shared_rate_limit()
            skip_shared_wait = False
            headers = {
                "Accept": accept,
                "Authorization": f"Bearer {token.access_token}",
            }
            try:
                response = self._session.get(url, headers=headers, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt < self._max_retries:
                    with self._rate_limit_lock:
                        self.http_stats["retries"] += 1
                    self._sleep(min(2.0**attempt, 4.0))
                    continue
                raise GarminPersonalApiError(f"Erreur réseau Garmin Personal API sur {path}: {exc}") from exc

            resp_headers = getattr(response, "headers", None) or {}
            with self._rate_limit_lock:
                self.http_stats["total_requests"] += 1
                sc_key = str(response.status_code)
                self.http_stats["status_counts"][sc_key] = self.http_stats["status_counts"].get(sc_key, 0) + 1
                for hk, hv in resp_headers.items():
                    hk_low = str(hk).lower()
                    if "ratelimit" in hk_low or "rate-limit" in hk_low or hk_low == "retry-after":
                        self.http_stats["rate_limit_headers"][str(hk)] = str(hv)
                if response.status_code == 429:
                    self.http_stats["rate_limit_hits"] += 1

            if response.status_code == 401 and not retried_auth:
                retried_auth = True
                with self._rate_limit_lock:
                    self.http_stats["retries"] += 1
                token = self.ensure_token(force_refresh=True)
                continue

            if response.status_code in (429, 502, 503, 504) and attempt < self._max_retries:
                now = self._clock()
                parsed_wait, raw_hdr = parse_retry_after_seconds(resp_headers, now=now)
                if parsed_wait is not None:
                    wait_s = min(parsed_wait + RATE_LIMIT_MARGIN_SECONDS, MAX_RETRY_AFTER_SECONDS)
                else:
                    wait_s = min(1.5 * (attempt + 1), 6.0)
                with self._rate_limit_lock:
                    self.http_stats["retries"] += 1
                    self.http_stats["total_wait_seconds"] = round(
                        float(self.http_stats["total_wait_seconds"]) + wait_s, 2
                    )
                    if response.status_code == 429:
                        self._rate_limit_until = max(self._rate_limit_until, now + wait_s)
                        self.http_stats["last_retry_after_seconds"] = round(wait_s, 2)
                LOGGER.warning(
                    "Garmin Personal API HTTP %s on %s (Retry-After=%r); retrying in %.1fs",
                    response.status_code,
                    path,
                    raw_hdr,
                    wait_s,
                )
                if response.status_code == 429 and self.on_rate_limit is not None:
                    try:
                        self.on_rate_limit(path, wait_s, raw_hdr)
                    except Exception:
                        LOGGER.debug("Rate-limit callback failed", exc_info=True)
                self._sleep(max(0.0, wait_s))
                skip_shared_wait = True
                continue

            if not response.ok:
                raise GarminPersonalHttpError(response.status_code, "GET", path, response.text.strip())
            return response

        raise GarminPersonalApiError(f"Nombre maximal de tentatives atteint sur {path}.")

    def get_json(self, path: str, *, params: Mapping[str, Any] | None = None) -> Any:
        response = self._request_raw(path, params=params, accept="application/json")
        if response.status_code == 204 or not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise GarminPersonalApiError(f"Réponse JSON invalide sur {path}") from exc

    # --- Account & reference (3 endpoints) ---
    def get_user_profile_settings(self) -> Any:
        return self.get_json("/userprofile-service/userprofile/settings")

    def get_heart_rate_zones(self) -> Any:
        return self.get_json("/biometric-service/heartRateZones/v2")

    def get_activity_types(self) -> Any:
        return self.get_json("/activity-service/activity/activityTypes/simple")

    # --- Activities (4 endpoints) ---
    def search_activities(
        self,
        *,
        start: int = 0,
        limit: int = DEFAULT_PAGE_SIZE,
        start_date: str | dt.date | None = None,
        end_date: str | dt.date | None = None,
        activity_type: str | None = None,
        activity_sub_type: str | None = None,
    ) -> Any:
        params: dict[str, Any] = {"start": int(start), "limit": int(limit)}
        if start_date is not None:
            params["startDate"] = _iso(start_date)
        if end_date is not None:
            params["endDate"] = _iso(end_date)
        if activity_type is not None:
            params["activityType"] = activity_type
        if activity_sub_type is not None:
            params["activitySubType"] = activity_sub_type
        return self.get_json("/activitylist-service/activities/search/activities", params=params)

    def get_activity(self, activity_id: int | str) -> Any:
        aid = self._validate_activity_id(activity_id)
        return self.get_json(f"/activity-service/activity/{aid}")

    def get_activity_workouts(self, activity_id: int | str) -> Any:
        aid = self._validate_activity_id(activity_id)
        return self.get_json(f"/activity-service/activity/{aid}/workouts")

    def download_activity(self, activity_id: int | str) -> bytes:
        aid = self._validate_activity_id(activity_id)
        response = self._request_raw(
            f"/download-service/files/activity/{aid}",
            accept="application/zip, application/x-zip-compressed, application/octet-stream",
        )
        if not response.content:
            raise GarminPersonalApiError(f"Fichier d'activité vide retourné pour {aid}.")
        return response.content

    # --- Range health / wellness / biometrics (11 endpoints) ---
    def get_daily_summaries(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(
            "/usersummary-service/v2/dailysummaries",
            params={"startDate": _iso(start_date), "endDate": _iso(end_date)},
        )

    def get_daily_steps(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(f"/usersummary-service/stats/steps/daily/{_iso(start_date)}/{_iso(end_date)}")

    def get_daily_stress(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(f"/usersummary-service/stats/stress/daily/{_iso(start_date)}/{_iso(end_date)}")

    def get_daily_hydration(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(f"/usersummary-service/stats/hydration/daily/{_iso(start_date)}/{_iso(end_date)}")

    def get_daily_sleep_summaries(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(
            "/sleep-service/sleep/dailySleepSummariesByDate",
            params={"startDate": _iso(start_date), "endDate": _iso(end_date)},
        )

    def get_daily_body_battery(
        self,
        start_date: str | dt.date,
        end_date: str | dt.date,
        *,
        chunks: int | None = None,
    ) -> Any:
        params: dict[str, Any] = {"startDate": _iso(start_date), "endDate": _iso(end_date)}
        if chunks is not None:
            params["chunks"] = int(chunks)
        return self.get_json("/wellness-service/wellness/bodyBattery/reports/daily", params=params)

    def get_daily_hrv_summaries(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(f"/hrv-service/hrv/daily/{_iso(start_date)}/{_iso(end_date)}")

    def get_daily_vo2_max(
        self,
        start_date: str | dt.date,
        end_date: str | dt.date,
        *,
        sport: Sequence[str] | None = None,
    ) -> Any:
        params = {"sport": list(sport)} if sport else None
        return self.get_json(
            f"/metrics-service/metrics/maxmet/daily/{_iso(start_date)}/{_iso(end_date)}", params=params
        )

    def get_weight_measurements(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(
            f"/weight-service/weight/range/{_iso(start_date)}/{_iso(end_date)}",
            params={"includeAll": "true"},
        )

    def get_effective_weight_goals(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(f"/goal-service/goal/user/effective/weightgoal/{_iso(start_date)}/{_iso(end_date)}")

    def get_wellness_activity_summaries(self, start_date: str | dt.date, end_date: str | dt.date) -> Any:
        return self.get_json(f"/wellnessactivity-service/activity/summary/range/{_iso(start_date)}/{_iso(end_date)}")

    # --- Per-day detailed health / wellness (8 endpoints) ---
    def get_daily_sleep(self, calendar_date: str | dt.date) -> Any:
        return self.get_json("/sleep-service/sleep/dailySleep", params={"date": _iso(calendar_date)})

    def get_daily_heart_rate(self, calendar_date: str | dt.date) -> Any:
        return self.get_json("/wellness-service/wellness/dailyHeartRate", params={"date": _iso(calendar_date)})

    def get_daily_hrv(self, calendar_date: str | dt.date) -> Any:
        return self.get_json(f"/hrv-service/hrv/{_iso(calendar_date)}")

    def get_fitness_age(self, calendar_date: str | dt.date) -> Any:
        return self.get_json(f"/fitnessage-service/fitnessage/v2/{_iso(calendar_date)}")

    def get_daily_spo2(self, calendar_date: str | dt.date) -> Any:
        return self.get_json(f"/wellness-service/wellness/daily/spo2acclimation/{_iso(calendar_date)}")

    def get_daily_food_logs(self, calendar_date: str | dt.date) -> Any:
        return self.get_json(f"/nutrition-service/food/logs/{_iso(calendar_date)}")

    def get_menstrual_cycle_summary(self, calendar_date: str | dt.date) -> Any:
        return self.get_json(f"/periodichealth-service/menstrualcycle/summary/{_iso(calendar_date)}")

    def get_menstrual_cycle_day_view(self, calendar_date: str | dt.date, today_date: str | dt.date) -> Any:
        return self.get_json(
            f"/periodichealth-service/menstrualcycle/dayview/{_iso(calendar_date)}",
            params={"todayDate": _iso(today_date)},
        )

    @staticmethod
    def _validate_activity_id(activity_id: int | str) -> str:
        raw = str(activity_id).strip()
        if not raw.isascii() or not raw.isdecimal() or int(raw) <= 0:
            raise GarminPersonalApiError(f"Identifiant d'activité Garmin invalide : {activity_id!r}")
        return raw


def extract_timeseries_from_activity_zip(payload: bytes, activity_id: str = "activity") -> pd.DataFrame:
    """Extract and parse timeseries from a Garmin Personal API activity download ZIP (or raw FIT)."""
    if not payload:
        return pd.DataFrame()
    if zipfile.is_zipfile(io.BytesIO(payload)):
        with zipfile.ZipFile(io.BytesIO(payload), "r") as zf:
            members = [info for info in zf.infolist() if not info.is_dir()]

            # Prefer FIT over GPX/TCX when multiple files are bundled
            def _priority(name: str) -> tuple[int, str]:
                lower = name.lower()
                if lower.endswith((".fit", ".fit.gz")):
                    return (0, lower)
                if lower.endswith((".gpx", ".gpx.gz")):
                    return (1, lower)
                if lower.endswith((".tcx", ".tcx.gz")):
                    return (2, lower)
                if lower.endswith(".zip"):
                    return (3, lower)
                return (9, lower)

            for info in sorted(members, key=lambda item: _priority(item.filename)):
                lower = info.filename.lower()
                data = zf.read(info)
                if lower.endswith(".zip") and zipfile.is_zipfile(io.BytesIO(data)):
                    nested = extract_timeseries_from_activity_zip(data, activity_id=activity_id)
                    if not nested.empty:
                        return nested
                elif lower.endswith(_TRACK_EXTENSIONS):
                    ts_df = parse_strava_track_file(data, filename=Path(info.filename).name)
                    if not ts_df.empty:
                        return ts_df
        return pd.DataFrame()

    # Fallback if raw uncompressed FIT bytes are returned directly
    return parse_strava_track_file(payload, filename=f"{activity_id}.fit")


def _flatten_payload_records(payload: Any) -> list[dict[str, Any]]:
    """Normalize a Garmin JSON payload (list, dict with data/summaries/list, or single dict) to list[dict]."""
    if payload is None:
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in (
            "data",
            "dailySummaries",
            "hrvSummaries",
            "sleepSummaries",
            "dailyWeightSummaries",
            "dateWeightList",
            "activitySummaries",
            "summaries",
            "items",
            "values",
        ):
            nested = payload.get(key)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]
        return [payload]
    return []


def _extract_display_name(profile_payload: Any) -> str:
    if not isinstance(profile_payload, dict):
        return ""
    for key in ("displayName", "fullName", "userName", "firstName"):
        val = profile_payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    user_data = profile_payload.get("userData")
    if isinstance(user_data, dict):
        for key in ("displayName", "fullName", "firstName"):
            val = user_data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _count_payload_items(payload: Any) -> int:
    if payload is None:
        return 0
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        if not payload:
            return 0
        for key in (
            "data",
            "dailySummaries",
            "hrvSummaries",
            "sleepSummaries",
            "dailyWeightSummaries",
            "dateWeightList",
            "activitySummaries",
            "summaries",
            "items",
        ):
            nested = payload.get(key)
            if isinstance(nested, list):
                return len(nested)
        return 1
    return 1


@dataclass
class GarminPersonalImportService:
    """Alternative Garmin Connect integration powered by the official Personal API."""

    storage: CsvStorage
    config: Config
    client_factory: Callable[..., GarminPersonalApiClient] = GarminPersonalApiClient
    last_sync_stats: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.activities = ActivitiesRepo(self.storage)
        self.daily_repo = GarminPersonalDailyRepo(self.storage)
        self.datasets = ActivityDatasets(self.config, self.storage)
        self.original_files = GarminOriginalFiles(self.storage, self.config)

    # ------------------------------------------------------------------
    # Credential & connection lifecycle (Fernet-encrypted, zero passwords)
    # ------------------------------------------------------------------
    def _try_fernet(self) -> Any:
        try:
            return get_fernet(self.config.encryption_key)
        except Exception:
            return None

    def _require_fernet(self) -> Any:
        fernet = self._try_fernet()
        if fernet is None:
            raise RuntimeError("Définissez ENCRYPTION_KEY dans `.env` pour chiffrer la clé Garmin Personal API.")
        return fernet

    @property
    def has_encryption_key(self) -> bool:
        return self._try_fernet() is not None

    @property
    def is_connected(self) -> bool:
        return self.connection_info().connected

    def _credential_file(self) -> Path:
        base = self.config.garmin_token_store or (self.config.data_dir / "garmin_tokens")
        if base.suffix == ".enc":
            return base.parent / "garmin_personal_api.enc"
        return base / "garmin_personal_api.enc"

    def _raw_root(self) -> Path:
        return self.config.data_dir / "raw" / "garmin_personal"

    def _athlete_raw_dir(self, athlete_id: str) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(athlete_id))
        return self._raw_root() / (safe or "default")

    def _load_stored_envelope(self, fernet: Any) -> dict[str, Any] | None:
        path = self._credential_file()
        if not path.exists():
            return None
        try:
            raw = path.read_text(encoding="utf-8").strip()
            if not raw:
                return None
            decrypted = decrypt_text(fernet, raw)
            if not decrypted:
                return None
            parsed = json.loads(decrypted)
            if isinstance(parsed, dict) and parsed.get("api_key"):
                return parsed
        except Exception:
            return None
        return None

    def _save_envelope(self, fernet: Any, envelope: dict[str, Any]) -> None:
        path = self._credential_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encrypt_text(fernet, json.dumps(envelope)), encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass

    def connection_info(self) -> GarminPersonalConnectionInfo:
        fernet = self._try_fernet()
        if fernet is not None:
            env = self._load_stored_envelope(fernet)
            if env is not None:
                return GarminPersonalConnectionInfo(
                    connected=True,
                    domain=str(env.get("domain") or self.config.garmin_domain),
                    key_hint=str(env.get("key_hint") or ""),
                    display_name=str(env.get("display_name") or ""),
                    token_expires_at=_finite_float(env.get("token_expires_at")),
                    source="encrypted_store",
                )
        env_key = getattr(self.config, "garmin_personal_api_key", None)
        if env_key and str(env_key).strip():
            return GarminPersonalConnectionInfo(
                connected=True,
                domain=self.config.garmin_domain,
                key_hint=redact(str(env_key).strip()),
                display_name="Variable .env",
                token_expires_at=None,
                source="env",
            )
        return GarminPersonalConnectionInfo(connected=False, domain=self.config.garmin_domain)

    def connect(self, api_key: str, *, domain: str = "garmin.com") -> GarminPersonalConnectionInfo:
        """Validate the Personal API key live, fetch profile name, and persist encrypted envelope."""
        clean_key = validate_personal_api_key(api_key)
        clean_domain = (domain or "garmin.com").strip().lower()
        if clean_domain not in VALID_PERSONAL_DOMAINS:
            raise ValueError("Le domaine Garmin doit être garmin.com ou garmin.cn.")

        fernet = self._require_fernet()
        with self.client_factory(clean_key, domain=clean_domain) as client:
            token = client.ensure_token(force_refresh=True)
            display_name = ""
            try:
                profile = client.get_user_profile_settings()
                display_name = _extract_display_name(profile)
            except Exception as exc:
                LOGGER.warning("Profile check succeeded partially after token exchange: %s", exc)

        base_url = PERSONAL_API_HOSTS[clean_domain]
        envelope = {
            "v": 1,
            "api_key": clean_key,
            "domain": clean_domain,
            "key_hint": redact(clean_key),
            "display_name": display_name,
            "key_fingerprint": key_fingerprint(base_url, clean_key),
            "access_token": token.access_token,
            "token_expires_at": token.expires_at,
            "connected_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        self._save_envelope(fernet, envelope)
        return GarminPersonalConnectionInfo(
            connected=True,
            domain=clean_domain,
            key_hint=envelope["key_hint"],
            display_name=display_name,
            token_expires_at=token.expires_at,
            source="encrypted_store",
        )

    def test_connection(self) -> dict[str, Any]:
        """Verify live connectivity by refreshing/checking the JWT and fetching profile settings."""
        t0 = time.perf_counter()
        with self._build_authenticated_client() as client:
            token = client.ensure_token(force_refresh=False)
            profile = client.get_user_profile_settings()
            display_name = _extract_display_name(profile)
        return {
            "ok": True,
            "display_name": display_name,
            "token_expires_at": token.expires_at,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def disconnect(self) -> bool:
        path = self._credential_file()
        if path.exists():
            path.unlink()
            return True
        return False

    def _build_authenticated_client(self) -> GarminPersonalApiClient:
        fernet = self._try_fernet()
        stored = self._load_stored_envelope(fernet) if fernet is not None else None
        if stored is not None:
            api_key = str(stored["api_key"])
            domain = str(stored.get("domain") or self.config.garmin_domain)
            base_url = PERSONAL_API_HOSTS.get(domain, PERSONAL_API_HOSTS["garmin.com"])
            expected_fp = key_fingerprint(base_url, api_key)
            cached_token: BearerToken | None = None
            if (
                stored.get("access_token")
                and stored.get("token_expires_at")
                and stored.get("key_fingerprint") == expected_fp
            ):
                cached_token = BearerToken(
                    access_token=str(stored["access_token"]),
                    expires_at=float(stored["token_expires_at"]),
                )

            def _persist_refreshed(new_token: BearerToken) -> None:
                if fernet is None:
                    return
                updated = dict(stored)
                updated["access_token"] = new_token.access_token
                updated["token_expires_at"] = new_token.expires_at
                updated["key_fingerprint"] = expected_fp
                self._save_envelope(fernet, updated)

            return self.client_factory(
                api_key,
                domain=domain,
                bearer_token=cached_token,
                on_token_refreshed=_persist_refreshed,
            )

        env_key = getattr(self.config, "garmin_personal_api_key", None)
        if env_key and str(env_key).strip():
            return self.client_factory(str(env_key).strip(), domain=self.config.garmin_domain)

        raise RuntimeError(
            "Aucune clé Garmin Personal API configurée. Connectez-vous dans Settings → Intégrations → Garmin Connect."
        )

    def _endpoint_prefs_file(self) -> Path:
        return self._raw_root() / "endpoint_prefs.json"

    def load_disabled_endpoints(self) -> set[str]:
        """Return opted-out endpoint IDs (persisted JSON, defaults to DEFAULT_DISABLED_ENDPOINTS)."""
        valid_ids = {spec["id"] for spec in ENDPOINT_CATALOG}
        path = self._endpoint_prefs_file()
        if not path.exists():
            return set(DEFAULT_DISABLED_ENDPOINTS)
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("disabled_endpoints"), list):
                return {str(ep) for ep in parsed["disabled_endpoints"] if str(ep) in valid_ids}
        except (OSError, ValueError):
            LOGGER.warning("Unreadable endpoint preferences; using the defaults", exc_info=True)
        return set(DEFAULT_DISABLED_ENDPOINTS)

    def save_disabled_endpoints(self, disabled: Iterable[str]) -> set[str]:
        """Persist opted-out endpoint IDs cleanly without touching DuckDB locks."""
        valid_ids = {spec["id"] for spec in ENDPOINT_CATALOG}
        cleaned = sorted({str(ep) for ep in disabled if str(ep) in valid_ids})
        path = self._endpoint_prefs_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            path,
            {"v": 1, "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(), "disabled_endpoints": cleaned},
        )
        return set(cleaned)

    # ------------------------------------------------------------------
    # Full collection sync (Activities + FIT + Workouts + ALL 21 Health APIs)
    # ------------------------------------------------------------------
    def sync_all(
        self,
        athlete_id: str,
        *,
        days: int = 14,
        include_activities: bool = True,
        include_health_ranges: bool = True,
        include_daily_details: bool = True,
        daily_detail_days: int | None = None,
        disabled_endpoints: Iterable[str] | None = None,
        max_workers: int = DEFAULT_WORKERS,
        end_date: dt.date | None = None,
        progress_callback: Callable[[int, int, str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Collect all enabled endpoints from the official Garmin Personal API."""
        if not str(athlete_id).strip():
            raise ValueError("athlete_id must not be empty")
        if days <= 0:
            raise ValueError("days must be positive")

        def _report(done: int, total: int, stage: str, detail: str = "") -> None:
            if progress_callback is not None:
                try:
                    progress_callback(done, total, stage, detail)
                except Exception:
                    LOGGER.debug("Progress callback failed", exc_info=True)

        t_start = time.perf_counter()
        today = end_date or dt.datetime.now(dt.timezone.utc).date()
        start_date = today - dt.timedelta(days=int(days) - 1)
        effective_detail_days = (
            min(int(days), int(daily_detail_days))
            if daily_detail_days is not None
            else min(int(days), DEFAULT_DETAIL_DAYS_CAP)
        )
        detail_start = today - dt.timedelta(days=max(1, effective_detail_days) - 1)
        opted_out = (
            self.load_disabled_endpoints() if disabled_endpoints is None else {str(ep) for ep in disabled_endpoints}
        )

        outcomes: dict[str, EndpointSyncOutcome] = {}
        collected_datasets: dict[str, Any] = {}
        http_stats: dict[str, Any] = {}
        activity_stats: dict[str, Any] = {
            "imported_ids": [],
            "merged_ids": [],
            "duplicate_ids": [],
            "remote_proposal_ids": [],
            "timeseries_count": 0,
            "workouts_collected": 0,
            "fit_files_saved": 0,
            "summaries_scanned": 0,
        }

        _report(0, 1, "auth", "Échange de la clé Personal API contre un jeton JWT...")
        with self._build_authenticated_client() as client:
            if hasattr(client, "on_rate_limit"):
                client.on_rate_limit = lambda _path, wait_s, raw_hdr: _report(
                    0,
                    1,
                    "rate_limit",
                    (
                        f"⏳ Limite API Garmin (HTTP 429) — pause exacte de {wait_s:.1f} s "
                        f"(Retry-After: {raw_hdr or 'auto'})..."
                    ),
                )
            client.ensure_token(force_refresh=False)

            # Stage 1: Profile, HR zones, activity types (3 endpoints)
            _report(0, 3, "profile", "Collecte profil, zones FC et types d'activités...")
            for idx, (ep_id, fn) in enumerate(
                (
                    ("profile_settings", client.get_user_profile_settings),
                    ("heart_rate_zones", client.get_heart_rate_zones),
                    ("activity_types", client.get_activity_types),
                ),
                start=1,
            ):
                if ep_id in opted_out:
                    outcomes[ep_id] = self._skipped_outcome(ep_id, "Désactivé (opt-out)")
                else:
                    payload, outcome = self._call_single_endpoint(ep_id, fn)
                    outcomes[ep_id] = outcome
                    if payload is not None:
                        collected_datasets[ep_id] = payload
                _report(idx, 3, "profile", _catalog_label(ep_id))

            # Stage 2: Activities + Details + Workouts + Original FIT ZIP (4 endpoints)
            if include_activities and "activities_search" not in opted_out:
                activity_stats = self._sync_activities(
                    client,
                    athlete_id=athlete_id,
                    start_date=start_date,
                    end_date=today,
                    max_workers=max_workers,
                    opted_out=opted_out,
                    outcomes=outcomes,
                    progress_callback=_report,
                )
            else:
                reason = "Désactivé (opt-out)" if "activities_search" in opted_out else "Désactivé dans les options"
                for ep_id in ("activities_search", "activity_detail", "activity_workouts", "activity_download"):
                    outcomes[ep_id] = self._skipped_outcome(ep_id, reason)

            # Stage 3: All 11 range-based health / wellness / biometrics endpoints
            range_specs: tuple[tuple[str, Callable[[dt.date, dt.date], Any]], ...] = (
                ("daily_summaries", client.get_daily_summaries),
                ("steps", client.get_daily_steps),
                ("stress", client.get_daily_stress),
                ("hydration", client.get_daily_hydration),
                ("sleep_summaries", client.get_daily_sleep_summaries),
                ("body_battery", client.get_daily_body_battery),
                ("hrv_summaries", client.get_daily_hrv_summaries),
                ("vo2_max", client.get_daily_vo2_max),
                ("weight_measurements", client.get_weight_measurements),
                ("weight_goals", client.get_effective_weight_goals),
                ("wellness_activity_summaries", client.get_wellness_activity_summaries),
            )
            if include_health_ranges:
                total_r = len(range_specs)
                for idx, (ep_id, fn) in enumerate(range_specs, start=1):
                    if ep_id in opted_out:
                        outcomes[ep_id] = self._skipped_outcome(ep_id, "Désactivé (opt-out)")
                    else:
                        _report(idx - 1, total_r, "health_ranges", f"Collecte {_catalog_label(ep_id)}...")
                        payload, outcome = self._call_range_endpoint(
                            ep_id,
                            fn,
                            start_date=start_date,
                            end_date=today,
                        )
                        outcomes[ep_id] = outcome
                        if payload:
                            collected_datasets[ep_id] = payload
                    _report(idx, total_r, "health_ranges", _catalog_label(ep_id))
            else:
                for ep_id, _ in range_specs:
                    outcomes[ep_id] = self._skipped_outcome(ep_id, "Désactivé dans les options")

            # Stage 4: All 8 per-day detailed endpoints
            detail_dates = [
                detail_start + dt.timedelta(days=offset) for offset in range((today - detail_start).days + 1)
            ]
            day_specs: tuple[tuple[str, Callable[[dt.date], Any]], ...] = (
                ("daily_sleep", client.get_daily_sleep),
                ("daily_heart_rate", client.get_daily_heart_rate),
                ("daily_hrv", client.get_daily_hrv),
                ("fitness_age", client.get_fitness_age),
                ("daily_spo2", client.get_daily_spo2),
                ("food_logs", client.get_daily_food_logs),
                ("menstrual_cycle_summary", client.get_menstrual_cycle_summary),
                ("menstrual_cycle_day_view", lambda d: client.get_menstrual_cycle_day_view(d, today)),
            )
            if include_daily_details and detail_dates:
                total_d = len(day_specs)
                for idx, (ep_id, fn) in enumerate(day_specs, start=1):
                    if ep_id in opted_out:
                        outcomes[ep_id] = self._skipped_outcome(ep_id, "Désactivé (opt-out)")
                    else:
                        _report(
                            idx - 1,
                            total_d,
                            "health_daily",
                            f"Détail jour par jour : {_catalog_label(ep_id)} ({len(detail_dates)} j)...",
                        )
                        payload, outcome = self._call_per_day_endpoint(ep_id, fn, detail_dates)
                        outcomes[ep_id] = outcome
                        if payload:
                            collected_datasets[ep_id] = payload
                    _report(idx, total_d, "health_daily", _catalog_label(ep_id))
            else:
                for ep_id, _ in day_specs:
                    outcomes[ep_id] = self._skipped_outcome(ep_id, "Désactivé dans les options")

            http_stats = dict(getattr(client, "http_stats", {}) or {})

        # Stage 5: Persist lossless raw archive + normalized daily wellness table
        _report(0, 1, "persist_health", "Enregistrement des données santé & biométrie...")
        daily_rows_upserted = self._persist_health_data(
            athlete_id=athlete_id,
            collected_datasets=collected_datasets,
            outcomes=outcomes,
            start_date=start_date,
            end_date=today,
            detail_days=effective_detail_days if include_daily_details else 0,
        )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        ordered_outcomes = [outcomes[spec["id"]].to_dict() for spec in ENDPOINT_CATALOG if spec["id"] in outcomes]
        ok_count = sum(1 for o in ordered_outcomes if o["status"] == "ok")
        empty_count = sum(1 for o in ordered_outcomes if o["status"] == "empty")
        skipped_count = sum(1 for o in ordered_outcomes if o["status"] == "skipped")
        err_count = sum(1 for o in ordered_outcomes if o["status"] == "error")

        summary = {
            "synced_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "athlete_id": str(athlete_id),
            "days": int(days),
            "start_date": start_date.isoformat(),
            "end_date": today.isoformat(),
            "detail_days": effective_detail_days if include_daily_details else 0,
            "total_ms": total_ms,
            "endpoints_total": len(ENDPOINT_CATALOG),
            "endpoints_ok": ok_count,
            "endpoints_empty": empty_count,
            "endpoints_skipped": skipped_count,
            "endpoints_error": err_count,
            "disabled_endpoints": sorted(opted_out),
            "http_stats": http_stats,
            "daily_rows_upserted": daily_rows_upserted,
            "activities": activity_stats,
            "endpoints": ordered_outcomes,
        }
        self._save_manifest(athlete_id, summary)
        self.last_sync_stats = summary
        _report(1, 1, "done", "Synchronisation Personal API terminée")
        return summary

    # ------------------------------------------------------------------
    # Readers for UI explorer / export
    # ------------------------------------------------------------------
    def load_last_manifest(self, athlete_id: str) -> dict[str, Any] | None:
        path = self._athlete_raw_dir(athlete_id) / "sync_manifest.json"
        if not path.exists():
            return None
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def load_daily_wellness(self, athlete_id: str) -> pd.DataFrame:
        df = self.daily_repo.list(athleteId=str(athlete_id))
        if df.empty or "date" not in df.columns:
            return df
        return df.sort_values("date", ascending=False).reset_index(drop=True)

    def load_raw_dataset(self, athlete_id: str, dataset_id: str) -> Any:
        path = self._athlete_raw_dir(athlete_id) / "datasets" / f"{dataset_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def list_saved_datasets(self, athlete_id: str) -> list[str]:
        ds_dir = self._athlete_raw_dir(athlete_id) / "datasets"
        if not ds_dir.is_dir():
            return []
        return sorted(p.stem for p in ds_dir.glob("*.json"))

    def build_export_bundle_json(self, athlete_id: str) -> str:
        """Build a single non-secret JSON snapshot of all collected Personal API health/profile datasets."""
        manifest = self.load_last_manifest(athlete_id) or {}
        datasets = {ds: self.load_raw_dataset(athlete_id, ds) for ds in self.list_saved_datasets(athlete_id)}
        bundle = {
            "exported_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "athlete_id": str(athlete_id),
            "manifest": manifest,
            "datasets": datasets,
        }
        return json.dumps(bundle, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Internal endpoint callers
    # ------------------------------------------------------------------
    def _skipped_outcome(self, ep_id: str, reason: str) -> EndpointSyncOutcome:
        meta = _catalog_entry(ep_id)
        return EndpointSyncOutcome(
            endpoint_id=ep_id,
            category=meta["category"],
            label=meta["label"],
            status="skipped",
            detail=reason,
        )

    def _call_single_endpoint(
        self,
        ep_id: str,
        fn: Callable[[], Any],
    ) -> tuple[Any, EndpointSyncOutcome]:
        meta = _catalog_entry(ep_id)
        t0 = time.perf_counter()
        try:
            payload = fn()
            elapsed = (time.perf_counter() - t0) * 1000.0
            count = _count_payload_items(payload)
            return payload, EndpointSyncOutcome(
                endpoint_id=ep_id,
                category=meta["category"],
                label=meta["label"],
                status="ok" if count > 0 else "empty",
                items=count,
                requests_made=1,
                duration_ms=elapsed,
            )
        except GarminPersonalHttpError as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            status = "empty" if exc.status_code in (204, 404) else "error"
            return None, EndpointSyncOutcome(
                endpoint_id=ep_id,
                category=meta["category"],
                label=meta["label"],
                status=status,
                requests_made=1,
                duration_ms=elapsed,
                detail=str(exc),
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return None, EndpointSyncOutcome(
                endpoint_id=ep_id,
                category=meta["category"],
                label=meta["label"],
                status="error",
                requests_made=1,
                duration_ms=elapsed,
                detail=str(exc),
            )

    def _call_range_endpoint(
        self,
        ep_id: str,
        fn: Callable[[dt.date, dt.date], Any],
        *,
        start_date: dt.date,
        end_date: dt.date,
    ) -> tuple[list[dict[str, Any]], EndpointSyncOutcome]:
        meta = _catalog_entry(ep_id)
        window = ENDPOINT_MAX_WINDOW_DAYS.get(ep_id, 31)
        chunks = iter_date_chunks(start_date, end_date, window)
        t0 = time.perf_counter()
        records: list[dict[str, Any]] = []
        errors: list[str] = []
        requests_made = 0

        for chunk_start, chunk_end in chunks:
            requests_made += 1
            try:
                payload = fn(chunk_start, chunk_end)
                records.extend(_flatten_payload_records(payload))
            except GarminPersonalHttpError as exc:
                if exc.status_code not in (204, 404):
                    errors.append(f"{chunk_start}..{chunk_end}: HTTP {exc.status_code}")
                    if exc.status_code in (401, 403, 429):
                        break
            except Exception as exc:
                errors.append(f"{chunk_start}..{chunk_end}: {exc}")

        elapsed = (time.perf_counter() - t0) * 1000.0
        if records:
            status = "ok"
        elif errors:
            status = "error"
        else:
            status = "empty"
        return records, EndpointSyncOutcome(
            endpoint_id=ep_id,
            category=meta["category"],
            label=meta["label"],
            status=status,
            items=len(records),
            requests_made=requests_made,
            duration_ms=elapsed,
            detail="; ".join(errors[:2]),
        )

    def _call_per_day_endpoint(
        self,
        ep_id: str,
        fn: Callable[[dt.date], Any],
        dates: Sequence[dt.date],
    ) -> tuple[dict[str, Any], EndpointSyncOutcome]:
        meta = _catalog_entry(ep_id)
        t0 = time.perf_counter()
        by_date: dict[str, Any] = {}
        errors: list[str] = []
        requests_made = 0

        for day in dates:
            requests_made += 1
            try:
                payload = fn(day)
                if payload is not None and _count_payload_items(payload) > 0:
                    by_date[day.isoformat()] = payload
            except GarminPersonalHttpError as exc:
                if exc.status_code not in (204, 404):
                    errors.append(f"{day}: HTTP {exc.status_code}")
                    if exc.status_code in (401, 403, 429):
                        break
            except Exception as exc:
                errors.append(f"{day}: {exc}")

        elapsed = (time.perf_counter() - t0) * 1000.0
        if by_date:
            status = "ok"
        elif errors:
            status = "error"
        else:
            status = "empty"
        return by_date, EndpointSyncOutcome(
            endpoint_id=ep_id,
            category=meta["category"],
            label=meta["label"],
            status=status,
            items=len(by_date),
            requests_made=requests_made,
            duration_ms=elapsed,
            detail="; ".join(errors[:2]),
        )

    # ------------------------------------------------------------------
    # Activities + FIT ZIP + Workouts ingestion into RunningManager store
    # ------------------------------------------------------------------
    def _sync_activities(
        self,
        client: GarminPersonalApiClient,
        *,
        athlete_id: str,
        start_date: dt.date,
        end_date: dt.date,
        max_workers: int,
        opted_out: set[str],
        outcomes: dict[str, EndpointSyncOutcome],
        progress_callback: Callable[[int, int, str, str], None],
    ) -> dict[str, Any]:
        progress_callback(0, 1, "activities_list", "Récupération de la liste des activités Garmin...")
        t_list = time.perf_counter()
        summaries: list[dict[str, Any]] = []
        list_requests = 0
        offset = 0
        cutoff_dt = dt.datetime.combine(start_date, dt.time.min, tzinfo=dt.timezone.utc)

        try:
            while True:
                list_requests += 1
                page = client.search_activities(
                    start=offset,
                    limit=DEFAULT_PAGE_SIZE,
                    start_date=start_date,
                    end_date=end_date,
                )
                if page is None:
                    break
                if not isinstance(page, list):
                    raise GarminPersonalApiError("Liste d'activités invalide retournée par Garmin Personal API.")
                if not page:
                    break
                reached_cutoff = False
                for item in page:
                    if not isinstance(item, dict):
                        continue
                    started = GarminImportService._activity_datetime(item)
                    if started is not None and started < cutoff_dt:
                        reached_cutoff = True
                        continue
                    summaries.append(item)
                offset += len(page)
                if len(page) < DEFAULT_PAGE_SIZE or reached_cutoff or list_requests >= 40:
                    break
            outcomes["activities_search"] = EndpointSyncOutcome(
                endpoint_id="activities_search",
                category="Activités",
                label=_catalog_label("activities_search"),
                status="ok" if summaries else "empty",
                items=len(summaries),
                requests_made=list_requests,
                duration_ms=(time.perf_counter() - t_list) * 1000.0,
            )
        except Exception as exc:
            outcomes["activities_search"] = EndpointSyncOutcome(
                endpoint_id="activities_search",
                category="Activités",
                label=_catalog_label("activities_search"),
                status="error",
                requests_made=list_requests,
                duration_ms=(time.perf_counter() - t_list) * 1000.0,
                detail=str(exc),
            )
            for ep_id in ("activity_detail", "activity_workouts", "activity_download"):
                outcomes[ep_id] = self._skipped_outcome(ep_id, "Liste d'activités en erreur")
            return {
                "imported_ids": [],
                "merged_ids": [],
                "duplicate_ids": [],
                "remote_proposal_ids": [],
                "timeseries_count": 0,
                "workouts_collected": 0,
                "fit_files_saved": 0,
                "summaries_scanned": 0,
            }

        # Classify against existing activities (1 DB read)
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
        dup_fit_jobs: list[tuple[str, str]] = []  # (dup_id, garmin_aid)
        new_jobs: list[tuple[str, dict[str, Any]]] = []
        seen_new_ids: set[str] = set()

        for summary in summaries:
            aid = GarminImportService._activity_id(summary)
            if not aid or aid in seen_new_ids:
                continue
            summary_norm = GarminImportService._normalize_activity(summary)

            if aid in existing_ids:
                existing_row = existing_rows_by_id[aid]
                cur_state = state_map.get(aid)
                proposed, new_state = metadata_svc.compute_remote_reconciliation(
                    remote_name=str(summary_norm.get("name") or ""),
                    remote_description=str(summary_norm.get("description") or ""),
                    source=GARMIN_PROVIDER,
                    current_row=existing_row,
                    existing_state=cur_state,
                )
                if new_state is not None:
                    state_updates[aid] = new_state
                    state_map[aid] = new_state
                if proposed:
                    remote_proposal_ids.append(aid)
                if not self._timeseries_exists(aid):
                    dup_fit_jobs.append((aid, aid))
                continue

            raw_json_path = self._raw_root() / "activities" / f"{aid}.json"
            summary_row = self._map_activity_row(summary_norm, athlete_id, False, raw_json_path)
            dup_id = match_index.find_duplicate(
                summary_row,
                extra_start_times=(summary_norm.get("start_date"), summary_norm.get("start_date_local")),
            )
            if dup_id is not None and dup_id != aid:
                duplicate_ids.append(aid)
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
                    dup_fit_jobs.append((dup_id, aid))
                continue

            seen_new_ids.add(aid)
            match_index.add(summary_row)
            new_jobs.append((aid, summary))

        # Bounded concurrent fetch of detail + workouts + FIT ZIP
        t_fetch = time.perf_counter()
        detail_ok = 0
        detail_req = 0
        detail_err: list[str] = []
        workouts_ok = 0
        workouts_req = 0
        fit_ok = 0
        fit_req = 0
        fit_err: list[str] = []

        want_detail = "activity_detail" not in opted_out
        want_workouts = "activity_workouts" not in opted_out
        want_download = "activity_download" not in opted_out
        if not want_download:
            dup_fit_jobs = []

        fetched_new: dict[str, tuple[dict[str, Any], Any, bytes | None]] = {}
        fetched_dup_fit: dict[str, bytes] = {}
        total_jobs = len(new_jobs) + len(dup_fit_jobs)

        def _fetch_new(
            item: tuple[str, dict[str, Any]],
        ) -> tuple[str, dict[str, Any], Any, bytes | None, list[str], list[str]]:
            aid, summ = item
            d_errs: list[str] = []
            f_errs: list[str] = []
            merged_summary = dict(summ)
            workouts: Any = None
            zip_bytes: bytes | None = None

            if want_detail:
                try:
                    detail = client.get_activity(aid)
                    if isinstance(detail, dict):
                        merged_summary = {**summ, **detail}
                except Exception as exc:
                    d_errs.append(f"{aid}: {exc}")

            if want_workouts:
                try:
                    workouts = client.get_activity_workouts(aid)
                except GarminPersonalHttpError as exc:
                    if exc.status_code not in (204, 404):
                        LOGGER.debug("Workouts unavailable for %s: %s", aid, exc)
                except Exception:
                    LOGGER.warning("Could not fetch the workout of activity %s", aid, exc_info=True)

            if want_download:
                try:
                    zip_bytes = client.download_activity(aid)
                except Exception as exc:
                    f_errs.append(f"{aid}: {exc}")

            return aid, merged_summary, workouts, zip_bytes, d_errs, f_errs

        def _fetch_dup(item: tuple[str, str]) -> tuple[str, bytes | None, str | None]:
            dup_id, garmin_aid = item
            try:
                return dup_id, client.download_activity(garmin_aid), None
            except Exception as exc:
                return dup_id, None, f"{garmin_aid}: {exc}"

        workers = max(1, min(int(max_workers), total_jobs)) if total_jobs > 0 else 1
        completed = 0
        if total_jobs > 0:
            progress_callback(0, total_jobs, "activities_fetch", f"Téléchargement FIT & détails ({total_jobs})...")
            if workers == 1:
                for it in new_jobs:
                    aid, merged_s, wk, zbytes, d_errs, f_errs = _fetch_new(it)
                    detail_req += 1
                    workouts_req += 1
                    fit_req += 1
                    if not d_errs:
                        detail_ok += 1
                    detail_err.extend(d_errs)
                    if wk is not None and _count_payload_items(wk) > 0:
                        workouts_ok += 1
                    if zbytes:
                        fit_ok += 1
                    fit_err.extend(f_errs)
                    fetched_new[aid] = (merged_s, wk, zbytes)
                    completed += 1
                    progress_callback(
                        completed, total_jobs, "activities_fetch", str(merged_s.get("activityName") or aid)
                    )
                for dit in dup_fit_jobs:
                    dup_id, zbytes, err = _fetch_dup(dit)
                    fit_req += 1
                    if zbytes:
                        fetched_dup_fit[dup_id] = zbytes
                        fit_ok += 1
                    elif err:
                        fit_err.append(err)
                    completed += 1
                    progress_callback(completed, total_jobs, "activities_fetch", f"Enrichissement FIT {dup_id}")
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_new = {pool.submit(_fetch_new, it): it[0] for it in new_jobs}
                    fut_dup = {pool.submit(_fetch_dup, it): it[0] for it in dup_fit_jobs}
                    for fut in concurrent.futures.as_completed([*fut_new.keys(), *fut_dup.keys()]):
                        if fut in fut_new:
                            aid, merged_s, wk, zbytes, d_errs, f_errs = fut.result()
                            detail_req += 1
                            workouts_req += 1
                            fit_req += 1
                            if not d_errs:
                                detail_ok += 1
                            detail_err.extend(d_errs)
                            if wk is not None and _count_payload_items(wk) > 0:
                                workouts_ok += 1
                            if zbytes:
                                fit_ok += 1
                            fit_err.extend(f_errs)
                            fetched_new[aid] = (merged_s, wk, zbytes)
                            lbl = str(merged_s.get("activityName") or aid)
                        else:
                            dup_id, zbytes, err = fut.result()
                            fit_req += 1
                            if zbytes:
                                fetched_dup_fit[dup_id] = zbytes
                                fit_ok += 1
                            elif err:
                                fit_err.append(err)
                            lbl = f"Enrichissement FIT {dup_id}"
                        completed += 1
                        progress_callback(completed, total_jobs, "activities_fetch", lbl)

        fetch_ms = (time.perf_counter() - t_fetch) * 1000.0
        outcomes["activity_detail"] = (
            self._skipped_outcome("activity_detail", "Désactivé (opt-out)")
            if not want_detail
            else EndpointSyncOutcome(
                endpoint_id="activity_detail",
                category="Activités",
                label=_catalog_label("activity_detail"),
                status="ok" if detail_ok else ("error" if detail_err else "empty"),
                items=detail_ok,
                requests_made=detail_req,
                duration_ms=fetch_ms,
                detail="; ".join(detail_err[:2]),
            )
        )
        outcomes["activity_workouts"] = (
            self._skipped_outcome("activity_workouts", "Désactivé (opt-out)")
            if not want_workouts
            else EndpointSyncOutcome(
                endpoint_id="activity_workouts",
                category="Activités",
                label=_catalog_label("activity_workouts"),
                status="ok" if workouts_ok else "empty",
                items=workouts_ok,
                requests_made=workouts_req,
                duration_ms=fetch_ms,
            )
        )
        outcomes["activity_download"] = (
            self._skipped_outcome("activity_download", "Désactivé (opt-out)")
            if not want_download
            else EndpointSyncOutcome(
                endpoint_id="activity_download",
                category="Activités",
                label=_catalog_label("activity_download"),
                status="ok" if fit_ok else ("error" if fit_err else "empty"),
                items=fit_ok,
                requests_made=fit_req,
                duration_ms=fetch_ms,
                detail="; ".join(fit_err[:2]),
            )
        )

        # Persist raw JSON + original FIT ZIP + timeseries + activities table
        progress_callback(0, 1, "activities_persist", "Sauvegarde des activités et courbes FIT...")
        imported_ids: list[str] = []
        imported_with_ts: list[str] = []
        new_rows: list[dict[str, Any]] = []
        ts_batch: dict[str, pd.DataFrame] = {}
        laps_batch: dict[str, list[dict[str, Any]]] = {}
        fit_files_saved = 0

        for aid, _ in new_jobs:
            merged_s, wk, zbytes = fetched_new[aid]
            normalized = GarminImportService._normalize_activity(merged_s)
            if zbytes:
                normalized["laps"] = read_laps(zbytes)
            raw_path = self._save_raw_activity_snapshot(aid, normalized, merged_s, wk)
            has_ts = False
            if zbytes:
                self.original_files.save(aid, zbytes)
                laps_batch[aid] = normalized["laps"]
                fit_files_saved += 1
                ts_df = extract_timeseries_from_activity_zip(zbytes, activity_id=aid)
                if not ts_df.empty:
                    ts_batch[aid] = ts_df
                    has_ts = True
                    imported_with_ts.append(aid)
            new_rows.append(self._map_activity_row(normalized, athlete_id, has_ts, raw_path))
            state_updates[aid] = {
                "localNameEdited": False,
                "localDescriptionEdited": False,
                "lastRemoteName": str(normalized.get("name") or "").strip(),
                "lastRemoteDescription": str(normalized.get("description") or "").strip(),
                "pendingRemoteName": "",
                "pendingRemoteDescription": "",
                "pendingSource": "",
            }
            imported_ids.append(aid)

        for dup_id, zbytes in fetched_dup_fit.items():
            self.original_files.save(dup_id, zbytes)
            laps_batch[dup_id] = read_laps(zbytes)
            fit_files_saved += 1
            ts_df = extract_timeseries_from_activity_zip(zbytes, activity_id=dup_id)
            if not ts_df.empty:
                ts_batch[dup_id] = ts_df
                dup_row_updates.setdefault(dup_id, {})["hasTimeseries"] = True
                imported_with_ts.append(dup_id)

        self._persist_timeseries_batch(ts_batch)
        self._batch_persist_activities(new_rows, dup_row_updates)
        lap_svc = LapMetricsService(self.storage, self.config)
        for aid, laps in laps_batch.items():
            if laps and lap_svc.load(aid) is None:
                lap_svc.compute_and_store(athlete_id, {"id": aid, "laps": laps})
        metadata_svc.save_state_updates(state_updates)
        merged_ids = list(dup_row_updates.keys())

        touched_ids = list(dict.fromkeys([*imported_ids, *merged_ids]))
        if touched_ids:
            progress_callback(0, 1, "metrics", f"Calcul des métriques ({len(touched_ids)} activité(s))...")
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

        return {
            "imported_ids": imported_ids,
            "merged_ids": merged_ids,
            "duplicate_ids": duplicate_ids,
            "remote_proposal_ids": list(dict.fromkeys(remote_proposal_ids)),
            "timeseries_count": len(imported_with_ts),
            "workouts_collected": workouts_ok,
            "fit_files_saved": fit_files_saved,
            "summaries_scanned": len(summaries),
        }

    # ------------------------------------------------------------------
    # Health / Biometrics / Profile persistence (lossless JSON + daily table)
    # ------------------------------------------------------------------
    def _persist_health_data(
        self,
        *,
        athlete_id: str,
        collected_datasets: dict[str, Any],
        outcomes: dict[str, EndpointSyncOutcome],
        start_date: dt.date,
        end_date: dt.date,
        detail_days: int,
    ) -> int:
        ds_dir = self._athlete_raw_dir(athlete_id) / "datasets"
        ds_dir.mkdir(parents=True, exist_ok=True)
        for ds_id, payload in collected_datasets.items():
            target = ds_dir / f"{ds_id}.json"
            merged = self._merge_raw_dataset(target, payload)
            write_json_atomic(target, merged)

        daily_by_date = _build_daily_wellness_rows(athlete_id, collected_datasets)
        if not daily_by_date:
            return 0

        with self._exclusive():
            existing_df = self.daily_repo.list()
            by_key: dict[str, dict[str, Any]] = {}
            if not existing_df.empty and "dailyRecordId" in existing_df.columns:
                for _, row in existing_df.iterrows():
                    rid = str(row.get("dailyRecordId") or "")
                    if rid:
                        by_key[rid] = dict(row)

            for date_str, new_row in daily_by_date.items():
                rid = f"{athlete_id}:{date_str}"
                merged_row = dict(by_key.get(rid) or {})
                merged_row["dailyRecordId"] = rid
                merged_row["athleteId"] = str(athlete_id)
                merged_row["date"] = date_str
                for col, val in new_row.items():
                    if val is not None and val != "":
                        merged_row[col] = val
                by_key[rid] = merged_row

            out_rows = list(by_key.values())
            out_df = pd.DataFrame(out_rows)
            for col in self.daily_repo.headers:
                if col not in out_df.columns:
                    out_df[col] = None
            out_df = out_df[self.daily_repo.headers].sort_values(["athleteId", "date"]).reset_index(drop=True)
            self.storage.write_csv(self.daily_repo.file_name, out_df)
        return len(daily_by_date)

    @staticmethod
    def _merge_raw_dataset(target: Path, new_payload: Any) -> Any:
        if not target.exists():
            return new_payload
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return new_payload
        if isinstance(existing, dict) and isinstance(new_payload, dict):
            return {**existing, **new_payload}
        if isinstance(existing, list) and isinstance(new_payload, list):
            by_date: dict[str, Any] = {}
            unnamed: list[Any] = []
            for item in [*existing, *new_payload]:
                if isinstance(item, dict):
                    d = _extract_calendar_date(item)
                    if d:
                        by_date[d] = item
                    else:
                        unnamed.append(item)
                else:
                    unnamed.append(item)
            if by_date:
                return [by_date[k] for k in sorted(by_date.keys())] + unnamed
            return new_payload
        return new_payload

    def _save_manifest(self, athlete_id: str, summary: dict[str, Any]) -> None:
        base = self._athlete_raw_dir(athlete_id)
        base.mkdir(parents=True, exist_ok=True)
        write_json_atomic(base / "sync_manifest.json", summary)

    # ------------------------------------------------------------------
    # Storage helpers matching GarminImportService layout
    # ------------------------------------------------------------------
    def _timeseries_exists(self, activity_id: str) -> bool:
        return self.datasets.exists("timeseries", str(activity_id))

    def _save_raw_activity_snapshot(
        self,
        activity_id: str,
        normalized: dict[str, Any],
        detail: dict[str, Any],
        workouts: Any,
    ) -> Path:
        out_dir = self._raw_root() / "activities"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{activity_id}.json"
        payload = {
            **normalized,
            "garminPersonalActivity": detail,
            "garminPersonalWorkouts": workouts,
        }
        return write_json_atomic(path, payload)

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
            self.datasets.save("timeseries", aid, df)

    def _batch_persist_activities(
        self,
        new_rows: list[dict[str, Any]],
        row_updates: dict[str, dict[str, Any]],
    ) -> None:
        # The lock covers the read too: an edit made meanwhile in the UI must not be overwritten
        with self._exclusive():
            self._batch_persist_activities_locked(new_rows, row_updates)

    def _exclusive(self) -> contextlib.AbstractContextManager[None]:
        return self.storage.exclusive() if hasattr(self.storage, "exclusive") else contextlib.nullcontext()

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

    def _map_activity_row(
        self,
        activity: dict[str, Any],
        athlete_id: str,
        has_timeseries: bool,
        raw_path: Path,
    ) -> dict[str, Any]:
        distance_m = activity.get("distance")
        try:
            rel_path = str(raw_path.relative_to(self.config.data_dir))
        except ValueError:
            rel_path = str(raw_path)
        return {
            "activityId": str(activity["id"]),
            "athleteId": str(athlete_id),
            "source": GARMIN_PROVIDER,
            "sportType": activity.get("sport_type", ""),
            "name": activity.get("name", ""),
            "description": activity.get("description", ""),
            "startTime": activity.get("start_date_local") or activity.get("start_date"),
            "distanceKm": float(distance_m) / 1000.0 if distance_m is not None else None,
            "elapsedSec": activity.get("elapsed_time"),
            "movingSec": activity.get("moving_time"),
            "ascentM": activity.get("total_elevation_gain"),
            "avgHr": activity.get("average_heartrate"),
            "maxHr": activity.get("max_heartrate"),
            "hasTimeseries": has_timeseries,
            "polyline": None,
            "rawJsonPath": rel_path,
        }


# ----------------------------------------------------------------------
# Normalization of health/wellness payloads into `garmin_personal_daily`
# ----------------------------------------------------------------------
def _catalog_entry(ep_id: str) -> dict[str, str]:
    for spec in ENDPOINT_CATALOG:
        if spec["id"] == ep_id:
            return spec
    return {"id": ep_id, "category": "Autre", "label": ep_id, "path": ""}


def _catalog_label(ep_id: str) -> str:
    return _catalog_entry(ep_id)["label"]


def _build_daily_wellness_rows(
    athlete_id: str,
    datasets: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Aggregate normalized daily health/biometrics fields across all collected datasets."""
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    rows: dict[str, dict[str, Any]] = {}

    def _slot(date_str: str) -> dict[str, Any]:
        entry = rows.get(date_str)
        if entry is None:
            entry = {"athleteId": str(athlete_id), "date": date_str, "updatedAt": now_iso}
            rows[date_str] = entry
        return entry

    def _set_if(slot: dict[str, Any], col: str, val: Any) -> None:
        if val is not None and val != "":
            slot[col] = val

    # 1. Daily summaries v2 (supports both real nested v2 schema and flat legacy keys)
    for rec in _flatten_payload_records(datasets.get("daily_summaries")):
        d = _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        movement = rec.get("movement") if isinstance(rec.get("movement"), dict) else {}
        mv_steps = movement.get("steps") if isinstance(movement.get("steps"), dict) else {}
        calories = rec.get("calories") if isinstance(rec.get("calories"), dict) else {}
        hr_obj = rec.get("heartRate") if isinstance(rec.get("heartRate"), dict) else {}
        stress_obj = rec.get("stress") if isinstance(rec.get("stress"), dict) else {}
        bb_obj = rec.get("bodyBattery") if isinstance(rec.get("bodyBattery"), dict) else {}
        hyd_obj = rec.get("hydration") if isinstance(rec.get("hydration"), dict) else {}
        resp_obj = rec.get("respiration") if isinstance(rec.get("respiration"), dict) else {}
        pox_obj = rec.get("pulseOx") if isinstance(rec.get("pulseOx"), dict) else {}

        def _pick(
            primary: Mapping[str, Any],
            p_keys: tuple[str, ...],
            *fallback_keys: str,
            _rec: Mapping[str, Any] = rec,
        ) -> float | None:
            val = _first_finite(primary, *p_keys)
            return val if val is not None else _first_finite(_rec, *fallback_keys)

        _set_if(s, "steps", _pick(mv_steps, ("value",), "totalSteps", "steps"))
        _set_if(s, "distanceM", _pick(mv_steps, ("distanceInMeters",), "totalDistanceMeters", "distanceInMeters"))
        _set_if(s, "activeKcal", _pick(calories, ("burnedActive",), "activeKilocalories", "activeKcal"))
        _set_if(s, "bmrKcal", _pick(calories, ("burnedResting",), "bmrKilocalories", "bmrKcal"))
        _set_if(
            s,
            "restingHr",
            _pick(hr_obj, ("restingValue",), "restingHeartRate", "restingHeartRateInBeatsPerMinute"),
        )
        _set_if(s, "minHr", _pick(hr_obj, ("minValue",), "minHeartRate", "minHeartRateInBeatsPerMinute"))
        _set_if(s, "maxHr", _pick(hr_obj, ("maxValue",), "maxHeartRate", "maxHeartRateInBeatsPerMinute"))
        avg_stress = _pick(stress_obj, ("avgLevel",), "averageStressLevel", "overallStressLevel")
        max_stress = _pick(stress_obj, ("maxLevel",), "maxStressLevel")
        _set_if(s, "avgStress", avg_stress if (avg_stress is not None and avg_stress >= 0) else None)
        _set_if(s, "maxStress", max_stress if (max_stress is not None and max_stress >= 0) else None)
        _set_if(s, "bodyBatteryMin", _pick(bb_obj, ("minValue",), "bodyBatteryLowestValue"))
        _set_if(s, "bodyBatteryMax", _pick(bb_obj, ("maxValue",), "bodyBatteryHighestValue"))
        _set_if(s, "bodyBatteryCharged", _pick(bb_obj, ("chargedValue",), "bodyBatteryChargedValue"))
        _set_if(s, "bodyBatteryDrained", _pick(bb_obj, ("drainedValue",), "bodyBatteryDrainedValue"))
        _set_if(s, "hydrationMl", _first_finite(hyd_obj, "valueInML", "intakeInML"))
        _set_if(s, "spo2Avg", _pick(pox_obj, ("avgValue",), "averageSpo2", "averageSpO2"))
        _set_if(
            s,
            "respirationAvg",
            _pick(resp_obj, ("avgValue",), "avgWakingRespirationValue", "averageRespirationValue"),
        )

    # 2. Steps
    for rec in _flatten_payload_records(datasets.get("steps")):
        d = _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        _set_if(s, "steps", _first_finite(rec, "totalSteps", "steps"))
        _set_if(s, "distanceM", _first_finite(rec, "totalDistance", "totalDistanceMeters"))

    # 3. Stress
    for rec in _flatten_payload_records(datasets.get("stress")):
        d = _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        vals = rec.get("values") if isinstance(rec.get("values"), dict) else rec
        avg_st = _first_finite(vals, "overallStressLevel", "averageStressLevel", "avgStressLevel")
        max_st = _first_finite(vals, "maxStressLevel")
        _set_if(s, "avgStress", avg_st if (avg_st is not None and avg_st >= 0) else None)
        _set_if(s, "maxStress", max_st if (max_st is not None and max_st >= 0) else None)

    # 4. Hydration
    for rec in _flatten_payload_records(datasets.get("hydration")):
        d = _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        _set_if(s, "hydrationMl", _first_finite(rec, "valueInML", "hydrationValueInML", "totalHydrationInML"))

    # 5. Sleep summaries & detailed daily sleep
    for rec in _flatten_payload_records(datasets.get("sleep_summaries")):
        d = _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        _populate_sleep_fields(s, rec)

    if isinstance(datasets.get("daily_sleep"), dict):
        for date_key, payload in datasets["daily_sleep"].items():
            if isinstance(payload, dict):
                dto = payload.get("dailySleepDTO") if isinstance(payload.get("dailySleepDTO"), dict) else payload
                d = _extract_calendar_date(dto) or str(date_key)
                _populate_sleep_fields(_slot(d), dto)

    # 6. Body Battery (also derives min/max from bodyBatteryValuesArray when absent at root)
    for rec in _flatten_payload_records(datasets.get("body_battery")):
        d = _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        bb_min = _first_finite(rec, "lowestValue", "bodyBatteryLowestValue", "minValue")
        bb_max = _first_finite(rec, "highestValue", "bodyBatteryHighestValue", "maxValue")
        if (bb_min is None or bb_max is None) and isinstance(rec.get("bodyBatteryValuesArray"), list):
            vals = [
                _finite_float(pair[1])
                for pair in rec["bodyBatteryValuesArray"]
                if isinstance(pair, (list, tuple)) and len(pair) >= 2
            ]
            clean_vals = [v for v in vals if v is not None]
            if clean_vals:
                if bb_min is None:
                    bb_min = min(clean_vals)
                if bb_max is None:
                    bb_max = max(clean_vals)
        _set_if(s, "bodyBatteryMin", bb_min)
        _set_if(s, "bodyBatteryMax", bb_max)
        _set_if(s, "bodyBatteryCharged", _first_finite(rec, "charged", "bodyBatteryChargedValue"))
        _set_if(s, "bodyBatteryDrained", _first_finite(rec, "drained", "bodyBatteryDrainedValue"))

    # 7. HRV summaries & detailed daily HRV
    for rec in _flatten_payload_records(datasets.get("hrv_summaries")):
        d = _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        _set_if(s, "hrvLastNightAvg", _first_finite(rec, "lastNightAvg", "lastNight5MinHigh"))
        _set_if(s, "hrvWeeklyAvg", _first_finite(rec, "weeklyAvg"))
        if rec.get("status"):
            s["hrvStatus"] = str(rec["status"])

    if isinstance(datasets.get("daily_hrv"), dict):
        for date_key, payload in datasets["daily_hrv"].items():
            if isinstance(payload, dict):
                summary = payload.get("hrvSummary") if isinstance(payload.get("hrvSummary"), dict) else payload
                d = _extract_calendar_date(summary) or str(date_key)
                s = _slot(d)
                _set_if(s, "hrvLastNightAvg", _first_finite(summary, "lastNightAvg"))
                _set_if(s, "hrvWeeklyAvg", _first_finite(summary, "weeklyAvg"))
                if summary.get("status"):
                    s["hrvStatus"] = str(summary["status"])

    # 8. VO2 max
    for rec in _flatten_payload_records(datasets.get("vo2_max")):
        generic = rec.get("generic") if isinstance(rec.get("generic"), dict) else rec
        d = _extract_calendar_date(generic) or _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        _set_if(s, "vo2Max", _first_finite(generic, "vo2MaxPreciseValue", "vo2MaxValue"))
        if "vo2Max" not in s and isinstance(rec.get("cycling"), dict):
            _set_if(s, "vo2Max", _first_finite(rec["cycling"], "vo2MaxPreciseValue", "vo2MaxValue"))

    # 9. Weight measurements (Garmin often stores grams, e.g. 68500 -> 68.5 kg)
    for rec in _flatten_payload_records(datasets.get("weight_measurements")):
        d = _extract_calendar_date(rec)
        if not d:
            continue
        s = _slot(d)
        raw_w = _first_finite(rec, "weight", "weightInGrams", "weightKg")
        if raw_w is not None:
            weight_kg = raw_w / 1000.0 if raw_w > 500.0 else raw_w
            _set_if(s, "weightKg", round(weight_kg, 3))
        _set_if(s, "bodyFatPct", _first_finite(rec, "bodyFat", "bodyFatPercentage"))

    # 10. Per-day HR, Fitness Age, SpO2
    if isinstance(datasets.get("daily_heart_rate"), dict):
        for date_key, payload in datasets["daily_heart_rate"].items():
            if isinstance(payload, dict):
                d = _extract_calendar_date(payload) or str(date_key)
                s = _slot(d)
                _set_if(s, "restingHr", _first_finite(payload, "restingHeartRate", "lastSevenDaysAvgRestingHeartRate"))
                _set_if(s, "minHr", _first_finite(payload, "minHeartRate"))
                _set_if(s, "maxHr", _first_finite(payload, "maxHeartRate"))

    if isinstance(datasets.get("fitness_age"), dict):
        for date_key, payload in datasets["fitness_age"].items():
            if isinstance(payload, dict):
                d = _extract_calendar_date(payload) or str(date_key)
                fa = _first_finite(payload, "fitnessAge", "achievableFitnessAge")
                if fa is not None:
                    _set_if(_slot(d), "fitnessAge", round(fa, 1))

    if isinstance(datasets.get("daily_spo2"), dict):
        for date_key, payload in datasets["daily_spo2"].items():
            if isinstance(payload, dict):
                d = _extract_calendar_date(payload) or str(date_key)
                _set_if(_slot(d), "spo2Avg", _first_finite(payload, "averageSpO2", "averageSpo2", "latestSpO2"))

    return rows


def _populate_sleep_fields(slot: dict[str, Any], rec: Mapping[str, Any]) -> None:
    def _set(col: str, val: float | None) -> None:
        if val is not None:
            slot[col] = val

    _set("sleepSec", _first_finite(rec, "sleepTimeSeconds", "durationInSeconds"))
    _set("deepSleepSec", _first_finite(rec, "deepSleepSeconds"))
    _set("lightSleepSec", _first_finite(rec, "lightSleepSeconds"))
    _set("remSleepSec", _first_finite(rec, "remSleepSeconds"))
    _set("awakeSec", _first_finite(rec, "awakeSleepSeconds", "awakeDurationInSeconds"))
    _set("respirationAvg", _first_finite(rec, "averageRespirationValue", "averageRespiration"))
    _set("spo2Avg", _first_finite(rec, "averageSpO2Value", "averageSpO2"))

    scores = rec.get("sleepScores")
    if isinstance(scores, dict):
        overall = scores.get("overall")
        if isinstance(overall, dict):
            _set("sleepScore", _first_finite(overall, "value"))
        else:
            _set("sleepScore", _first_finite(scores, "overall"))
    else:
        _set("sleepScore", _first_finite(rec, "sleepScore"))
