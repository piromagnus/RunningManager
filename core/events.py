"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Typed in-process EventBus enabling decoupled inter-module reactions.
Handlers registered by disabled modules are skipped automatically.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DomainEvent:
    """Base class for all core domain events."""


@dataclass(frozen=True)
class ActivitiesImported(DomainEvent):
    athlete_id: str
    activity_ids: Tuple[str, ...]
    source: str


@dataclass(frozen=True)
class MetricsRecomputed(DomainEvent):
    athlete_id: Optional[str]
    activity_ids: Tuple[str, ...]


@dataclass(frozen=True)
class PlannedSessionChanged(DomainEvent):
    athlete_id: str
    affected_date: dt.date


@dataclass(frozen=True)
class AthleteChanged(DomainEvent):
    athlete_id: str


E = TypeVar("E", bound=DomainEvent)
EventHandler = Callable[[DomainEvent], None]


@dataclass
class _RegisteredHandler:
    module_id: str
    handler: EventHandler


class EventBus:
    """Synchronous typed pub/sub bus aware of module activation state."""

    def __init__(
        self,
        is_module_enabled: Optional[Callable[[str], bool]] = None,
        telemetry: Optional[Any] = None,
    ) -> None:
        self._subscribers: Dict[Type[DomainEvent], List[_RegisteredHandler]] = {}
        self._is_module_enabled = is_module_enabled or (lambda _mid: True)
        self._telemetry = telemetry

    def set_enabled_checker(self, checker: Callable[[str], bool]) -> None:
        self._is_module_enabled = checker

    def subscribe(
        self,
        event_type: Type[E],
        handler: Callable[[E], None],
        *,
        module_id: str = "core",
    ) -> None:
        handlers = self._subscribers.setdefault(event_type, [])
        handlers.append(_RegisteredHandler(module_id=module_id, handler=handler))  # type: ignore[arg-type]

    def publish(self, event: DomainEvent) -> int:
        """Dispatch event to all active subscribers. Returns count invoked."""
        invoked = 0
        failed = 0
        t0 = time.perf_counter()
        ev_name = type(event).__name__
        for reg in self._subscribers.get(type(event), []):
            if reg.module_id != "core" and not self._is_module_enabled(reg.module_id):
                continue
            try:
                reg.handler(event)
                invoked += 1
            except Exception as exc:
                failed += 1
                LOGGER.exception(
                    "Event handler failed for %s in module '%s'",
                    ev_name,
                    reg.module_id,
                )
                if self._telemetry is not None:
                    self._telemetry.track(
                        f"event.{ev_name}",
                        "handler_error",
                        category="error",
                        module_id=reg.module_id,
                        status="error",
                        metadata={"error_type": type(exc).__name__},
                    )
        if self._telemetry is not None:
            dur = (time.perf_counter() - t0) * 1000.0
            meta: Dict[str, Any] = {"invoked": invoked, "failed": failed}
            if hasattr(event, "source"):
                meta["source"] = getattr(event, "source")
            if hasattr(event, "activity_ids"):
                meta["activities_count"] = len(getattr(event, "activity_ids") or ())
            self._telemetry.track(
                f"event.{ev_name}",
                "publish",
                category="event_bus",
                module_id="core",
                status="error" if failed else "ok",
                duration_ms=dur,
                athlete_id=getattr(event, "athlete_id", None) or "",
                metadata=meta,
            )
        return invoked

    def clear(self) -> None:
        self._subscribers.clear()
