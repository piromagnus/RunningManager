"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Typed in-process EventBus enabling decoupled inter-module reactions.
Handlers registered by disabled modules are skipped automatically.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Type, TypeVar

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

    def __init__(self, is_module_enabled: Optional[Callable[[str], bool]] = None) -> None:
        self._subscribers: Dict[Type[DomainEvent], List[_RegisteredHandler]] = {}
        self._is_module_enabled = is_module_enabled or (lambda _mid: True)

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
        for reg in self._subscribers.get(type(event), []):
            if reg.module_id != "core" and not self._is_module_enabled(reg.module_id):
                continue
            try:
                reg.handler(event)
                invoked += 1
            except Exception:
                LOGGER.exception(
                    "Event handler failed for %s in module '%s'",
                    type(event).__name__,
                    reg.module_id,
                )
        return invoked

    def clear(self) -> None:
        self._subscribers.clear()
