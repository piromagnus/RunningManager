"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Configuration loading utilities.

Loads environment variables from `.env`, validates required values, and ensures
data directories exist. Secrets are never logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import find_dotenv, load_dotenv
from streamlit.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Config:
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


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_config() -> Config:
    """Load configuration from environment and provision directories."""
    # project_root = Path(__file__).resolve().parents[1]
    load_dotenv(find_dotenv(), override=True)
    # load_dotenv(project_root / ".env.local", override=False)

    data_dir_str = os.getenv("DATA_DIR", "./data")
    data_dir = Path(data_dir_str).expanduser().resolve()

    strava_client_id = os.getenv("STRAVA_CLIENT_ID")
    strava_client_secret = os.getenv("STRAVA_CLIENT_SECRET")
    strava_redirect_uri = os.getenv("STRAVA_REDIRECT_URI")
    encryption_key = os.getenv("ENCRYPTION_KEY")
    mapbox_token = os.getenv("MAPBOX_API_KEY")
    garmin_email = os.getenv("GARMIN_EMAIL")
    garmin_password = os.getenv("GARMIN_PASSWORD")
    garmin_domain = os.getenv("GARMIN_DOMAIN", "garmin.com").strip().lower()
    garmin_token_store_str = os.getenv("GARMIN_TOKEN_STORE")
    garmin_personal_api_key = os.getenv("GARMIN_PERSONAL_API_KEY")

    timeseries_dir = data_dir / "timeseries"
    raw_strava_dir = data_dir / "raw" / "strava"
    laps_dir = data_dir / "laps"
    metrics_ts_dir = data_dir / "metrics_ts"
    speed_profile_dir = data_dir / "speed_profil"
    garmin_token_store = (
        Path(garmin_token_store_str).expanduser() if garmin_token_store_str else data_dir / "garmin_tokens"
    )
    if not garmin_token_store.is_absolute():
        garmin_token_store = (Path.cwd() / garmin_token_store).resolve()

    # Load n_cluster with default of 5
    n_cluster_str = os.getenv("N_CLUSTER", "5")
    try:
        n_cluster = int(n_cluster_str)
    except (ValueError, TypeError):
        n_cluster = 5

    _ensure_dir(data_dir)
    _ensure_dir(timeseries_dir)
    _ensure_dir(raw_strava_dir)
    _ensure_dir(laps_dir)
    _ensure_dir(metrics_ts_dir)
    _ensure_dir(speed_profile_dir)

    return Config(
        strava_client_id=strava_client_id,
        strava_client_secret=strava_client_secret,
        strava_redirect_uri=strava_redirect_uri,
        data_dir=data_dir,
        encryption_key=encryption_key,
        timeseries_dir=timeseries_dir,
        raw_strava_dir=raw_strava_dir,
        laps_dir=laps_dir,
        mapbox_token=mapbox_token,
        metrics_ts_dir=metrics_ts_dir,
        speed_profile_dir=speed_profile_dir,
        n_cluster=n_cluster,
        garmin_email=garmin_email,
        garmin_password=garmin_password,
        garmin_domain=garmin_domain,
        garmin_token_store=garmin_token_store,
        garmin_personal_api_key=garmin_personal_api_key,
    )


def redact(value: Optional[str], keep_last: int = 4) -> str:
    """Return a redacted string suitable for logs (never log raw secrets)."""
    if not value:
        return ""
    if len(value) <= keep_last:
        return "***"
    return "***" + value[-keep_last:]


def have_crypto_key(cfg: Config) -> bool:
    return bool(cfg.encryption_key)
