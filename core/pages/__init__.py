"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core built-in pages (Home, Athlete, Settings) always available regardless
of which pluggable modules are enabled.
"""

from __future__ import annotations

from core.pages.athlete import render_athlete_page
from core.pages.home import render_home_page
from core.pages.settings import render_settings_page

__all__ = ["render_athlete_page", "render_home_page", "render_settings_page"]
