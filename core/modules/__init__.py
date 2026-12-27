"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Pluggable module registry, dependency resolution, and slot routing.
"""

from __future__ import annotations

from core.modules.contract import (
    EventSubscription,
    ModuleCategory,
    ModuleManifest,
    PageSpec,
    SlotContribution,
)
from core.modules.registry import ModuleRegistry

__all__ = [
    "EventSubscription",
    "ModuleCategory",
    "ModuleManifest",
    "ModuleRegistry",
    "PageSpec",
    "SlotContribution",
]
