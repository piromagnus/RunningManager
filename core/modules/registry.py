"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

ModuleRegistry manages discovery, Settings persistence of module toggles,
dependency checks, EventBus hook binding, and UI Slot collection.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

from core.events import EventBus
from core.modules.contract import ModuleManifest, PageSpec, SlotContribution
from core.storage.duckdb_store import DuckDBStore

LOGGER = logging.getLogger(__name__)


class ModuleRegistry:
    """Central registry for pluggable RunningManager modules."""

    def __init__(
        self,
        store: DuckDBStore,
        event_bus: EventBus,
        telemetry: Optional[Any] = None,
    ) -> None:
        self._store = store
        self._event_bus = event_bus
        self._telemetry = telemetry
        self._manifests: Dict[str, ModuleManifest] = {}
        self._order: List[str] = []
        self._event_bus.set_enabled_checker(self.is_enabled)

    def register(self, manifest: ModuleManifest) -> None:
        if manifest.id in self._manifests:
            raise ValueError(f"Duplicate module id '{manifest.id}'")
        self._manifests[manifest.id] = manifest
        self._order.append(manifest.id)

    def register_many(self, manifests: Sequence[ModuleManifest]) -> None:
        for manifest in manifests:
            self.register(manifest)

    def bind_hooks(self, api: Any) -> None:
        """Subscribe all registered module event hooks to the shared EventBus."""
        self._event_bus.clear()
        for module_id in self._order:
            manifest = self._manifests[module_id]
            for sub in manifest.hooks:
                self._event_bus.subscribe(
                    sub.event_type,
                    lambda event, _h=sub.handler: _h(api, event),
                    module_id=manifest.id,
                )

    def all_manifests(self) -> List[ModuleManifest]:
        return [self._manifests[mid] for mid in self._order]

    def get(self, module_id: str) -> Optional[ModuleManifest]:
        return self._manifests.get(module_id)

    def raw_enabled_flag(self, module_id: str) -> bool:
        """Return persisted enabled flag (falling back to manifest.default_enabled)."""
        manifest = self._manifests.get(module_id)
        if manifest is None:
            return False
        states = self._store.get_module_states()
        return states.get(module_id, manifest.default_enabled)

    def missing_dependencies(self, module_id: str) -> List[str]:
        """Return dependencies of module_id that are currently disabled or unregistered."""
        manifest = self._manifests.get(module_id)
        if manifest is None:
            return []
        missing: List[str] = []
        for dep in manifest.depends_on:
            if dep not in self._manifests or not self.is_enabled(dep):
                missing.append(dep)
        return missing

    def is_enabled(self, module_id: str) -> bool:
        """True only if module is enabled AND all its transitive dependencies are enabled."""
        return self._is_enabled_recursive(module_id, visited=set())

    def _is_enabled_recursive(self, module_id: str, *, visited: set[str]) -> bool:
        if module_id in visited:
            return False
        visited.add(module_id)
        manifest = self._manifests.get(module_id)
        if manifest is None:
            return False
        if not self.raw_enabled_flag(module_id):
            return False
        return all(self._is_enabled_recursive(dep, visited=visited) for dep in manifest.depends_on)

    def set_enabled(self, module_id: str, enabled: bool) -> None:
        if module_id not in self._manifests:
            raise KeyError(f"Unknown module '{module_id}'")
        self._store.set_module_enabled(module_id, enabled)
        if self._telemetry is not None:
            self._telemetry.track(
                "settings.module_toggle",
                "enable" if enabled else "disable",
                module_id="core",
                metadata={"target_module": module_id, "enabled": bool(enabled)},
            )

    def set_preset(self, enabled_ids: Sequence[str], *, preset_name: str = "custom") -> None:
        """Enable only modules in enabled_ids and disable all others."""
        enabled_set = set(enabled_ids)
        for mid in self._order:
            self._store.set_module_enabled(mid, mid in enabled_set)
        if self._telemetry is not None:
            self._telemetry.track(
                "settings.module_preset",
                "apply",
                module_id="core",
                metadata={"preset": preset_name, "enabled_count": len(enabled_set)},
            )

    def page_module_map(self) -> Dict[str, str]:
        """Map every registered page_id to its owning module_id."""
        mapping: Dict[str, str] = {}
        for mid in self._order:
            for spec in self._manifests[mid].pages:
                mapping[spec.page_id] = mid
        return mapping

    def enabled_pages(self) -> List[PageSpec]:
        pages: List[PageSpec] = []
        for mid in self._order:
            if not self.is_enabled(mid):
                continue
            pages.extend(self._manifests[mid].pages)
        return pages

    def slots_for(self, slot_name: str) -> List[SlotContribution]:
        """Return active slot contributions ordered by SlotContribution.order."""
        items: List[SlotContribution] = []
        for mid in self._order:
            if not self.is_enabled(mid):
                continue
            for contrib in self._manifests[mid].slots:
                if contrib.slot == slot_name:
                    items.append(contrib if contrib.module_id else replace(contrib, module_id=mid))
        return sorted(items, key=lambda c: (c.order, c.title))

    def dependents_of(self, module_id: str) -> List[str]:
        return [mid for mid in self._order if module_id in self._manifests[mid].depends_on]
