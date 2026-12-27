"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core metrics engine façade and physiological analytics exports.
"""

from __future__ import annotations

from typing import Any, List, Optional

from core.events import MetricsRecomputed
from services.metrics_service import MetricsComputationService


class MetricsEngine:
    """Thin core façade delegating to MetricsComputationService over DuckDBStore."""

    def __init__(self, api: Any) -> None:
        self._api = api

    def _service(self) -> MetricsComputationService:
        return MetricsComputationService(self._api.store, config=self._api.config)

    def recompute_all(self, athlete_id: Optional[str] = None) -> None:
        self._service().recompute_all(athlete_id=athlete_id)
        self._api.events.publish(MetricsRecomputed(athlete_id=athlete_id, activity_ids=()))

    def recompute_for_activities(self, activity_ids: List[str], *, athlete_id: Optional[str] = None) -> None:
        if not activity_ids:
            return
        self._service().recompute_for_activities(activity_ids)
        self._api.events.publish(MetricsRecomputed(athlete_id=athlete_id, activity_ids=tuple(activity_ids)))

    def recompute_missing(self, athlete_id: str) -> List[str]:
        recomputed = self._service().recompute_missing_activity_metrics(athlete_id)
        if recomputed:
            self._api.events.publish(MetricsRecomputed(athlete_id=athlete_id, activity_ids=tuple(recomputed)))
        return recomputed

    def list_missing_ids(self, athlete_id: str) -> List[str]:
        return self._service().list_activity_ids_missing_metrics(athlete_id)


__all__ = ["MetricsEngine"]
