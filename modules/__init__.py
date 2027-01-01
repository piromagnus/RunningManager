"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Discovery registry of all 9 pluggable RunningManager modules.
Adding a new module only requires creating modules/<name>/manifest.py and
appending its MANIFEST here (zero changes to app.py, Settings, or other modules).
"""

from __future__ import annotations

from typing import Tuple

from core.modules.contract import ModuleManifest
from modules.activities.manifest import MANIFEST as ACTIVITIES
from modules.analytics.manifest import MANIFEST as ANALYTICS
from modules.climbs.manifest import MANIFEST as CLIMBS
from modules.dashboard.manifest import MANIFEST as DASHBOARD
from modules.hr_zones.manifest import MANIFEST as HR_ZONES
from modules.integrations_garmin.manifest import MANIFEST as GARMIN
from modules.integrations_strava.manifest import MANIFEST as STRAVA
from modules.planner.manifest import MANIFEST as PLANNER
from modules.race_pacing.manifest import MANIFEST as RACE_PACING
from modules.similar_activities.manifest import MANIFEST as SIMILAR_ACTIVITIES
from modules.speed_profile.manifest import MANIFEST as SPEED_PROFILE


def all_module_manifests() -> Tuple[ModuleManifest, ...]:
    """Return all built-in pluggable module manifests in navigation order."""
    return (
        DASHBOARD,
        ACTIVITIES,
        ANALYTICS,
        CLIMBS,
        SIMILAR_ACTIVITIES,
        PLANNER,
        RACE_PACING,
        HR_ZONES,
        SPEED_PROFILE,
        STRAVA,
        GARMIN,
    )


__all__ = ["all_module_manifests"]
