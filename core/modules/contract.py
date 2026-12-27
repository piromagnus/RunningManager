"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Declarative contract every pluggable module implements in manifest.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Tuple, Type

from core.events import DomainEvent

ModuleCategory = Literal["core_view", "analysis", "coaching", "integration"]


@dataclass(frozen=True)
class PageSpec:
    """A Streamlit navigation page contributed by a module."""

    page_id: str
    title: str
    icon: str
    render: Callable[[Any], None]
    url_path: Optional[str] = None
    hidden: bool = False


@dataclass(frozen=True)
class SlotContribution:
    """A UI widget/tab/action injected into a host page slot."""

    slot: str
    title: str
    render: Callable[[Any, dict[str, Any]], None]
    order: int = 100
    module_id: str = ""


@dataclass(frozen=True)
class EventSubscription:
    """Declarative event subscription bound to a module lifecycle."""

    event_type: Type[DomainEvent]
    handler: Callable[[Any, DomainEvent], None]


@dataclass(frozen=True)
class ModuleManifest:
    """Complete declarative descriptor for a RunningManager module."""

    id: str
    name: str
    description: str
    category: ModuleCategory
    icon: str = "🧩"
    default_enabled: bool = True
    depends_on: Tuple[str, ...] = ()
    pages: Tuple[PageSpec, ...] = ()
    slots: Tuple[SlotContribution, ...] = ()
    hooks: Tuple[EventSubscription, ...] = ()
    extra_meta: dict[str, Any] = field(default_factory=dict)
