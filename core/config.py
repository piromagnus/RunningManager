"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Application configuration loading and secret redaction.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from dotenv import load_dotenv

from core.sports import DEFAULT_ANALYTICS_SPORTS, parse_sports_config_value


@dataclass(frozen=True)
class Config:
    """Immutable runtime configuration for RunningManager."""

    strava_client_id: Optional[str]
    strava_client_secret: Optional[str]
    strava_redirect_uri: Optional[str]
    data_dir: Path
    encryption_key: Optional[str]
    timeseries_dir: Path
    raw_strava_dir: Path
    laps_dir: Path
    mapbox_token: Optional[str]
    metrics_ts_dir: Path
    speed_profile_dir: Path
    n_cluster: int
    garmin_email: Optional[str] = None
    garmin_password: Optional[str] = None
    garmin_domain: str = "garmin.com"
    garmin_token_store: Optional[Path] = None
    garmin_personal_api_key: Optional[str] = None
    default_analytics_sports: Tuple[str, ...] = DEFAULT_ANALYTICS_SPORTS

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "running_manager.duckdb"

    @property
    def parquet_dir(self) -> Path:
        return self.data_dir / "parquet"

    @property
    def raw_garmin_dir(self) -> Path:
        return self.data_dir / "raw" / "garmin"


def _parse_optional_path(raw: Optional[str]) -> Optional[Path]:
    if not raw or not raw.strip():
        return None
    return Path(raw.strip()).expanduser().resolve()


def load_config(env_path: Optional[Path] = None) -> Config:
    """Load configuration from environment variables and optional .env file."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()

    data_dir = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
    timeseries_dir = data_dir / "timeseries"
    raw_strava_dir = data_dir / "raw" / "strava"
    laps_dir = data_dir / "laps"
    metrics_ts_dir = data_dir / "metrics_ts"
    speed_profile_dir = data_dir / "speed_profil"

    n_cluster_raw = os.getenv("N_CLUSTER", "5")
    try:
        n_cluster = max(2, int(n_cluster_raw))
    except ValueError:
        n_cluster = 5

    garmin_domain = (os.getenv("GARMIN_DOMAIN") or "garmin.com").strip().lower() or "garmin.com"
    garmin_token_store = _parse_optional_path(os.getenv("GARMIN_TOKEN_STORE")) or (data_dir / "garmin_tokens")
    default_analytics_sports = tuple(
        parse_sports_config_value(os.getenv("DEFAULT_ANALYTICS_SPORTS"), fallback=DEFAULT_ANALYTICS_SPORTS)
    )

    return Config(
        strava_client_id=os.getenv("STRAVA_CLIENT_ID"),
        strava_client_secret=os.getenv("STRAVA_CLIENT_SECRET"),
        strava_redirect_uri=os.getenv("STRAVA_REDIRECT_URI"),
        data_dir=data_dir,
        encryption_key=os.getenv("ENCRYPTION_KEY"),
        timeseries_dir=timeseries_dir,
        raw_strava_dir=raw_strava_dir,
        laps_dir=laps_dir,
        mapbox_token=os.getenv("MAPBOX_API_KEY"),
        metrics_ts_dir=metrics_ts_dir,
        speed_profile_dir=speed_profile_dir,
        n_cluster=n_cluster,
        garmin_email=os.getenv("GARMIN_EMAIL"),
        garmin_password=os.getenv("GARMIN_PASSWORD"),
        garmin_domain=garmin_domain,
        garmin_token_store=garmin_token_store,
        garmin_personal_api_key=os.getenv("GARMIN_PERSONAL_API_KEY"),
        default_analytics_sports=default_analytics_sports,
    )


def redact(secret: Optional[str]) -> str:
    """Return a log-safe redacted representation of a secret."""
    if not secret:
        return ""
    if len(secret) <= 4:
        return "****"
    return f"{secret[:2]}***{secret[-2:]}"
