"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Merges workouts stored twice, once from Garmin and once from Strava.

The Garmin activity stays, with the Strava title and notes, and takes over session links, race links and
climb exclusions. The raw Strava file is kept, so nothing is lost.

    python -m services.duplicate_merge_service            # list the duplicates
    python -m services.duplicate_merge_service --apply    # merge them (stop the app first)
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from core.ingestion.dedup import find_duplicate_pairs
from core.ingestion.metadata import ActivityMetadataService
from core.storage.duckdb_store import DuckDBStore
from persistence.repositories import ActivitiesRepo

LOGGER = logging.getLogger(__name__)

# Tables whose rows point to an activity and must follow it
REFERENCE_FILES = ("links.csv", "race-pacing-link.csv", "climb_exclusions.csv")
# Tables with one computed or technical row per activity: the Strava row is dropped
PER_ACTIVITY_FILES = ("activities.csv", "activities_metrics.csv", "activity_metadata_state.csv")
DATASETS = ("timeseries", "metrics_ts", "laps", "hr_zones", "speed_profil", "climbs", "route_fingerprints")


def _text(value: Any) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


@dataclass(frozen=True)
class DuplicatePair:
    garmin_id: str
    strava_id: str
    title: str
    notes: str


class DuplicateMergeService:
    def __init__(self, store: DuckDBStore, config: Any) -> None:
        self.store = store
        self.config = config
        self.activities = ActivitiesRepo(store)  # type: ignore[arg-type]

    def find(self) -> list[DuplicatePair]:
        """Return Garmin/Strava pairs, with the title and notes written on Strava."""
        acts = self.activities.list()
        if acts.empty:
            return []
        rows = {str(r["activityId"]): r for r in acts.to_dict("records")}
        pairs: list[DuplicatePair] = []
        for ids in find_duplicate_pairs(acts):
            by_source = {_text(rows[i].get("source")).lower(): i for i in ids}
            if set(by_source) != {"garmin", "strava"}:
                continue
            strava = rows[by_source["strava"]]
            raw = self._raw_detail(strava.get("rawJsonPath"))
            notes = _text(strava.get("description")) or _text(raw.get("description")) or _text(raw.get("private_note"))
            title = _text(strava.get("name")) or _text(raw.get("name"))
            pairs.append(DuplicatePair(by_source["garmin"], by_source["strava"], title, notes))
        return pairs

    def merge(self, pairs: list[DuplicatePair]) -> None:
        """Move everything to the Garmin activities, then delete the Strava rows and refresh the metrics."""
        if not pairs:
            return
        target = {p.strava_id: p.garmin_id for p in pairs}
        with self.store.exclusive():
            self._move_references(target)
            self._move_titles_and_empty_fields(pairs)
            for file_name in PER_ACTIVITY_FILES:
                df = self.store.read_csv(file_name)
                if not df.empty:
                    self.store.write_csv(file_name, df[~df["activityId"].astype(str).isin(target)])
            for dataset in DATASETS:
                self.store.delete_activities(dataset, list(target))
        for activity_id in [*target, *target.values()]:
            for cached in (self.store.base_dir / "race_pacing").glob(f"*_{activity_id}_comparison.csv"):
                cached.unlink(missing_ok=True)

        from core.metrics.fast_rebuild import rebuild_cache_parallel

        rebuild_cache_parallel(
            self.store, self.config, activity_ids=self.activities.list()["activityId"].astype(str).tolist()
        )

    def _move_references(self, target: dict[str, str]) -> None:
        for file_name in REFERENCE_FILES:
            df = self.store.read_csv(file_name)
            if df.empty or "activityId" not in df.columns:
                continue
            ids = df["activityId"].astype(str)
            if not ids.isin(target).any():
                continue
            moved = df.assign(activityId=ids.replace(target))
            # When both versions had the same link, keep the Garmin one
            own_columns = [c for c in ("plannedSessionId", "raceId", "segmentId") if c in moved.columns]
            moved = moved.assign(_moved=ids.isin(target)).sort_values("_moved", kind="stable")
            moved = moved.drop_duplicates(subset=["activityId", *own_columns]).sort_index().drop(columns="_moved")
            self.store.write_csv(file_name, moved)

    def _move_titles_and_empty_fields(self, pairs: list[DuplicatePair]) -> None:
        metadata = ActivityMetadataService(self.store)  # type: ignore[arg-type]
        states = metadata.load_state_map()
        for pair in pairs:
            garmin = self.activities.get(pair.garmin_id) or {}
            strava = self.activities.get(pair.strava_id) or {}
            state = states.get(pair.garmin_id, {})
            # A title typed in the app wins over the Strava one
            edited = _text(state.get("localNameEdited")).lower() in {"true", "1"}
            title = _text(garmin.get("name")) if edited or not pair.title else pair.title
            notes = _text(garmin.get("description")) or pair.notes
            # Saved as a local edit, so the next Garmin sync does not overwrite it
            metadata.save_local_edit(pair.garmin_id, title=title or "Activité", description=notes)
            missing = {k: strava.get(k) for k in ("raceId", "polyline") if _text(strava.get(k))}
            missing = {k: v for k, v in missing.items() if not _text(garmin.get(k))}
            if missing:
                self.activities.update(pair.garmin_id, missing)

    def _raw_detail(self, raw_path: Any) -> dict[str, Any]:
        if not _text(raw_path):
            return {}
        path = Path(self.config.data_dir) / _text(raw_path)
        try:
            detail = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            LOGGER.warning("Unreadable raw activity file %s", path)
            return {}
        return detail if isinstance(detail, dict) else {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge workouts stored both from Garmin and Strava.")
    parser.add_argument("--apply", action="store_true", help="merge the pairs instead of only listing them")
    args = parser.parse_args(argv)

    from core.api import create_core_api

    api = create_core_api()
    try:
        service = DuplicateMergeService(api.store, api.config)
        pairs = service.find()
        for pair in pairs:
            print(f"{pair.garmin_id} <- {pair.strava_id}  {pair.title}{'  [notes]' if pair.notes else ''}")
        print(f"{len(pairs)} duplicate(s)")
        if args.apply:
            service.merge(pairs)
            print(f"{len(service.find())} duplicate(s) left")
        return 0
    finally:
        api.close()


if __name__ == "__main__":
    raise SystemExit(main())
