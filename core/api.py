"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

CoreAPI — single public façade exposed by core/ to all pluggable modules.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

from core.config import Config, load_config
from core.events import EventBus
from core.modules.contract import ModuleManifest
from core.modules.registry import ModuleRegistry
from core.storage.duckdb_store import DuckDBStore
from core.telemetry import TelemetryService

LOGGER = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_API_CACHE: Dict[str, "CoreAPI"] = {}


@dataclass
class CoreAPI:
    """Façade unifying config, DuckDB/Parquet store, EventBus, ModuleRegistry, and Telemetry."""

    config: Config
    store: DuckDBStore
    events: EventBus
    registry: ModuleRegistry
    telemetry: TelemetryService

    @property
    def data_dir(self) -> Path:
        return self.config.data_dir

    def ensure_migrated(self) -> dict:
        """Run idempotent CSV -> DuckDB/Parquet migration once if needed."""
        return self.store.migrate_from_csv(self.config.data_dir)

    def register_modules(self, manifests: Sequence[ModuleManifest]) -> None:
        self.registry.register_many(manifests)
        self.registry.bind_hooks(self)

    def close(self) -> None:
        self.store.close()


def create_core_api(
    config: Optional[Config] = None,
    *,
    auto_migrate: bool = True,
    manifests: Sequence[ModuleManifest] = (),
) -> CoreAPI:
    """Create a fresh CoreAPI instance (ideal for tests and isolated runs)."""
    cfg = config or load_config()
    store = DuckDBStore(base_dir=cfg.data_dir)
    telemetry = TelemetryService(store=store)
    events = EventBus(telemetry=telemetry)
    registry = ModuleRegistry(store=store, event_bus=events, telemetry=telemetry)
    api = CoreAPI(config=cfg, store=store, events=events, registry=registry, telemetry=telemetry)
    if auto_migrate:
        api.ensure_migrated()
    if manifests:
        api.register_modules(manifests)
    return api


def get_core_api(
    config: Optional[Config] = None,
    *,
    manifests: Sequence[ModuleManifest] = (),
) -> CoreAPI:
    """Return a cached process-wide CoreAPI singleton keyed by data_dir."""
    cfg = config or load_config()
    key = str(cfg.data_dir.resolve())
    with _CACHE_LOCK:
        api = _API_CACHE.get(key)
        if api is None:
            api = create_core_api(cfg, auto_migrate=True, manifests=manifests)
            _API_CACHE[key] = api
        elif manifests and not api.registry.all_manifests():
            api.register_modules(manifests)
        return api


def reset_core_api_cache() -> None:
    """Close and clear cached CoreAPI instances (useful in tests)."""
    with _CACHE_LOCK:
        for api in _API_CACHE.values():
            try:
                api.close()
            except Exception:
                pass
        _API_CACHE.clear()
