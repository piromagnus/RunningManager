"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet

from core.storage.duckdb_store import DuckDBStore
from persistence.csv_storage import CsvStorage
from services.garmin_import_api import GarminImportService
from utils.config import Config


class _FakeGarth:
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def dumps(self) -> str:
        return self.payload


class FakeGarmin:
    def __init__(
        self,
        activities: list[dict[str, Any]],
        token_payload: str = "secret-garth-token",
        *,
        require_mfa: bool = False,
        full_name: str = "Pierre Test",
    ) -> None:
        self.activities = activities
        self.login_args: list[str | None] = []
        self.resume_args: list[tuple[Any, str]] = []
        self.activity_requests: list[str] = []
        self.started_at = dt.datetime.now(dt.timezone.utc)
        self.garth = _FakeGarth(token_payload)
        self.require_mfa = require_mfa
        self.full_name = full_name

    def login(self, tokenstore: str | None = None) -> Any:
        self.login_args.append(tokenstore)
        if tokenstore is None and self.require_mfa:
            return ("needs_mfa", {"signin_params": "opaque-mfa-state"})
        return (None, None)

    def resume_login(self, client_state: dict[str, Any], mfa_code: str) -> Any:
        self.resume_args.append((client_state, mfa_code))
        return ("oauth1", "oauth2")

    def get_activities(self, start: int = 0, limit: int = 20, activitytype: str | None = None):
        return self.activities[start : start + limit]

    def get_activity(self, activity_id: str) -> dict[str, Any]:
        self.activity_requests.append(activity_id)
        return {
            "activityId": int(activity_id),
            "activityName": "Trail test",
            "activityTypeDTO": {"typeKey": "trail_running"},
            "startTimeLocal": self.started_at.isoformat(),
            "startTimeGMT": self.started_at.isoformat(),
            "distance": 12000,
            "duration": 5400,
            "movingDuration": 5100,
            "elevationGain": 450,
            "averageHR": 145,
            "maxHR": 178,
        }

    def get_activity_details(self, activity_id: str) -> dict[str, Any]:
        start_timestamp = int(self.started_at.timestamp() * 1000)
        return {
            "metricDescriptors": [
                {"key": "directTimestamp"},
                {"key": "directDistance"},
                {"key": "directSpeed"},
                {"key": "directHeartRate"},
                {"key": "directLatitude"},
                {"key": "directLongitude"},
                {"key": "directElevation"},
                {"key": "directRunCadence"},
            ],
            "activityDetailMetrics": [
                {
                    "metrics": [
                        start_timestamp,
                        0,
                        2.5,
                        120,
                        45.1,
                        6.1,
                        250,
                        80,
                    ]
                },
                {
                    "metrics": [
                        start_timestamp + 1000,
                        2.5,
                        3.0,
                        130,
                        -45.2,
                        -6.2,
                        251,
                        82,
                    ]
                },
            ],
        }


@pytest.fixture
def config(tmp_path: Path) -> Config:
    timeseries_dir = tmp_path / "timeseries"
    metrics_ts_dir = tmp_path / "metrics_ts"
    speed_profile_dir = tmp_path / "speed_profil"
    for path in (timeseries_dir, metrics_ts_dir, speed_profile_dir):
        path.mkdir(parents=True)
    return Config(
        strava_client_id=None,
        strava_client_secret=None,
        strava_redirect_uri=None,
        data_dir=tmp_path,
        encryption_key=Fernet.generate_key().decode("ascii"),
        timeseries_dir=timeseries_dir,
        raw_strava_dir=tmp_path / "raw" / "strava",
        laps_dir=tmp_path / "laps",
        mapbox_token=None,
        metrics_ts_dir=metrics_ts_dir,
        speed_profile_dir=speed_profile_dir,
        n_cluster=5,
        garmin_email=None,
        garmin_password=None,
        garmin_token_store=tmp_path / "garmin_tokens",
    )


def test_sync_requires_encryption_key_and_reuses_encrypted_token(
    tmp_path: Path, config: Config
) -> None:
    env_cfg = replace(config, garmin_email="garmin@example.com", garmin_password="test-password")
    no_key_service = GarminImportService(
        storage=CsvStorage(base_dir=tmp_path),
        config=replace(env_cfg, encryption_key=None),
        client_factory=lambda **kwargs: FakeGarmin([]),
    )
    with pytest.raises(RuntimeError, match="ENCRYPTION_KEY"):
        no_key_service.sync_last_n_days("athlete-1", 14)

    first_client = FakeGarmin([], token_payload="garmin-oauth-secret-payload")
    second_client = FakeGarmin([], token_payload="garmin-oauth-secret-payload")
    clients = iter([first_client, second_client])
    service = GarminImportService(
        storage=CsvStorage(base_dir=tmp_path),
        config=env_cfg,
        client_factory=lambda **kwargs: next(clients),
    )

    assert service.sync_last_n_days("athlete-1", 14) == []
    assert first_client.login_args == [None]

    assert service.sync_last_n_days("athlete-1", 14) == []
    assert second_client.login_args == ["garmin-oauth-secret-payload"]


def test_ui_connect_mfa_sync_and_disconnect_without_env_credentials(
    tmp_path: Path, config: Config
) -> None:
    """UI login works with no GARMIN_EMAIL/GARMIN_PASSWORD in .env, handles 2-step MFA,
    writes timeseries to DuckDBStore, never stores passwords on disk, and disconnects cleanly."""
    store = DuckDBStore(base_dir=tmp_path)
    try:
        # Step 1: UI login triggers MFA without any .env credentials
        mfa_client = FakeGarmin([], token_payload="mfa-garth-session-token", require_mfa=True)
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        sync_client = FakeGarmin(
            [{"activityId": 987654321, "startTimeGMT": now_iso}],
            token_payload="mfa-garth-session-token",
        )
        clients = iter([mfa_client, sync_client])
        service = GarminImportService(
            storage=store,
            config=config,
            client_factory=lambda **kwargs: next(clients),
        )
        assert not service.is_connected

        res = service.connect("runner@example.com", "super-secret-pass", domain="garmin.com")
        assert res.status == "needs_mfa"
        assert res.mfa_state == {"signin_params": "opaque-mfa-state"}
        assert not service.is_connected

        # Step 2: Complete MFA -> encrypted token persisted, password never written to disk
        done = service.complete_mfa(
            res.client,
            res.mfa_state,
            "123456",
            domain=res.domain,
            account_hint=res.account_hint,
        )
        assert done.status == "connected"
        assert mfa_client.resume_args == [({"signin_params": "opaque-mfa-state"}, "123456")]

        raw_disk = (tmp_path / "garmin_tokens" / "garmin_tokens.enc").read_text(encoding="utf-8")
        assert "super-secret-pass" not in raw_disk
        assert "mfa-garth-session-token" not in raw_disk

        info = service.connection_info()
        assert info.connected is True
        assert info.domain == "garmin.com"
        assert info.display_name == "Pierre Test"

        # Step 3: Sync using only encrypted token (no .env email/password) -> DuckDB timeseries stored
        imported = service.sync_last_n_days("athlete-1", 14)
        assert imported == ["987654321"]
        assert sync_client.login_args == ["mfa-garth-session-token"]
        ts_df = store.read_activity_dataset("timeseries", "987654321")
        assert len(ts_df) == 2

        # Step 4: Disconnect removes encrypted token cleanly
        assert service.disconnect() is True
        assert not service.is_connected
    finally:
        store.close()


def test_garminconnect_03_di_client_dumps_and_upfront_mfa(tmp_path: Path, config: Config) -> None:
    """Shift-left contract: garminconnect >= 0.3.23 uses .client.dumps()/loads() (no .garth)
    and supports both upfront MFA code and 2-step MFA with method hint."""
    import json

    from garminconnect import Garmin

    # Verify real installed garminconnect exposes .client.dumps() and .client.loads()
    real_client = Garmin()
    assert hasattr(real_client, "client")
    assert hasattr(real_client.client, "dumps")
    assert hasattr(real_client.client, "loads")

    di_json = json.dumps({"di_token": "jwt-access", "di_refresh_token": "jwt-refresh", "di_client_id": "cid"})

    class _FakeDiInner:
        def dumps(self) -> str:
            return di_json

    class _FakeGarmin03:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.client = _FakeDiInner()
            self.login_args: list[str | None] = []
            self.full_name = "Pierre 0.3"

        def login(self, tokenstore: str | None = None) -> Any:
            self.login_args.append(tokenstore)
            if tokenstore is None and self.kwargs.get("prompt_mfa"):
                assert self.kwargs["prompt_mfa"]() == "654321"
            elif tokenstore is None and self.kwargs.get("return_on_mfa"):
                return ("needs_mfa", {"method": "email", "flow": "mobile"})
            return (None, None)

        def get_activities(self, start: int = 0, limit: int = 20, activitytype: str | None = None):
            return []

    store = DuckDBStore(base_dir=tmp_path)
    try:
        c_mfa = _FakeGarmin03
        created: list[_FakeGarmin03] = []

        def _factory(**kwargs: Any) -> _FakeGarmin03:
            inst = c_mfa(**kwargs)
            created.append(inst)
            return inst

        svc = GarminImportService(storage=store, config=config, client_factory=_factory)

        # 1. Without upfront code -> returns needs_mfa with method="email"
        r1 = svc.connect("runner@example.com", "pw")
        assert r1.status == "needs_mfa"
        assert r1.mfa_method == "email"

        # 2. With upfront code -> invokes prompt_mfa and persists encrypted DI JSON
        r2 = svc.connect("runner@example.com", "pw", mfa_code="654321")
        assert r2.status == "connected"
        assert r2.display_name == "Pierre 0.3"

        # 3. Sync reuses the exact DI JSON token string
        assert svc.sync_last_n_days("athlete-1", 7) == []
        assert created[-1].login_args == [di_json]
    finally:
        store.close()
