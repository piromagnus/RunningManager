"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Original Garmin FIT files: download, read, and use them as the source of series and laps.

The classic Garmin API returns about 2000 points per activity at most. The FIT file recorded by the watch
has all of them. Files are kept under `raw/garmin_personal/files/`, so an interrupted download resumes.

    python -m services.garmin_original_files --download   # works while the app is running
    python -m services.garmin_original_files --apply      # replaces the stored series (stop the app first)
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol

import pandas as pd

from core.ingestion.track_parser import parse_fit_laps, parse_strava_track_file
from services.activity_datasets import forget_series_caches

LOGGER = logging.getLogger(__name__)

# Garmin answers 429 above about 100 requests per minute
MIN_SECONDS_BETWEEN_DOWNLOADS = 0.7
VALUE_COLUMNS = ("hr", "paceKmh", "elevationM", "cadence", "lat", "lon")


class DownloadClient(Protocol):
    def download_activity(self, activity_id: int | str) -> bytes: ...


@dataclass
class ReplaceResult:
    replaced: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)  # the stored series is at least as complete
    without_file: list[str] = field(default_factory=list)


def iter_track_files(payload: bytes) -> Iterator[tuple[str, bytes]]:
    """Yield the name and content of every track of a Garmin download (a ZIP, possibly nested, or a bare FIT).

    FIT files come first. Activities uploaded by hand can be GPX or TCX files.
    """
    if not zipfile.is_zipfile(io.BytesIO(payload)):
        yield "activity.fit", payload
        return
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in sorted(archive.namelist(), key=lambda n: (not n.lower().endswith(".fit"), n)):
            if name.lower().endswith(".zip"):
                yield from iter_track_files(archive.read(name))
            elif name.lower().endswith((".fit", ".gpx", ".tcx")):
                yield name, archive.read(name)


def read_laps(payload: bytes) -> list[dict[str, Any]]:
    """Return the laps of a downloaded activity, or an empty list when the file has none or cannot be read."""
    try:
        fits = (data for name, data in iter_track_files(payload) if name.lower().endswith(".fit"))
        return next((laps for data in fits if (laps := parse_fit_laps(data))), [])
    except Exception:
        LOGGER.warning("Unreadable laps in a Garmin original file", exc_info=True)
        return []


def read_series(path: Path) -> pd.DataFrame:
    """Return the full-resolution series of a saved file, or an empty frame."""
    try:
        for name, data in iter_track_files(path.read_bytes()):
            df = parse_strava_track_file(data, filename=Path(name).name)
            if not df.empty:
                # An indoor activity has empty GPS columns; numbers everywhere keep one type per column
                return df.assign(**{c: pd.to_numeric(df[c], errors="coerce") for c in VALUE_COLUMNS if c in df})
    except Exception:
        LOGGER.warning("Unreadable Garmin original file %s", path, exc_info=True)
    return pd.DataFrame()


def is_more_complete(new: pd.DataFrame, stored: pd.DataFrame) -> bool:
    """True when `new` has more points and no column of `stored` would be lost."""
    if len(new) <= len(stored):
        return False
    return all(
        col in new.columns and new[col].notna().any()
        for col in VALUE_COLUMNS
        if col in stored.columns and stored[col].notna().any()
    )


class GarminOriginalFiles:
    def __init__(self, store: Any, config: Any) -> None:
        self.store = store
        self.config = config
        self.directory = Path(config.data_dir) / "raw" / "garmin_personal" / "files"

    def path(self, activity_id: str) -> Path:
        return self.directory / f"{activity_id}.zip"

    def save(self, activity_id: str, payload: bytes) -> Path:
        """Write through a temporary file, so a crash never leaves a truncated archive."""
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.path(activity_id)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, target)
        return target

    def download(
        self,
        client: DownloadClient,
        activity_ids: list[str],
        *,
        on_progress: Callable[[int, int], None] | None = None,
        min_interval: float = MIN_SECONDS_BETWEEN_DOWNLOADS,
    ) -> dict[str, str]:
        """Download the missing files and return the errors by activity."""
        todo = [a for a in activity_ids if not self.path(a).exists()]
        errors: dict[str, str] = {}
        for done, activity_id in enumerate(todo, start=1):
            if self.path(activity_id).exists():  # another download may have saved it meanwhile
                continue
            started = time.monotonic()
            try:
                self.save(activity_id, client.download_activity(activity_id))
            except Exception as exc:
                LOGGER.warning("Could not download the original file of activity %s", activity_id, exc_info=True)
                errors[activity_id] = str(exc)
            if on_progress is not None:
                on_progress(done, len(todo))
            time.sleep(max(0.0, min_interval - (time.monotonic() - started)))
        return errors

    def replace_series(self, activity_ids: list[str], *, max_workers: int | None = None) -> ReplaceResult:
        """Replace stored series with the more complete ones of the saved files. Metrics are not recomputed."""
        from core.metrics.fast_rebuild import _choose_worker_count, _create_portable_pool

        result = ReplaceResult(without_file=[a for a in activity_ids if not self.path(a).exists()])
        available = [a for a in activity_ids if self.path(a).exists()]
        paths = [self.path(a) for a in available]
        pool = _create_portable_pool(_choose_worker_count(len(paths), max_workers=max_workers)) if paths else None
        try:
            parsed = pool.map(read_series, paths) if pool is not None else map(read_series, paths)
            frames: list[pd.DataFrame] = []
            for activity_id, df in zip(available, parsed, strict=True):
                if is_more_complete(df, self.store.read_activity_dataset("timeseries", activity_id)):
                    frames.append(df.assign(activityId=activity_id))
                    result.replaced.append(activity_id)
                else:
                    result.kept.append(activity_id)
        finally:
            if pool is not None:
                pool.shutdown()
        if frames:
            self.store.write_activity_dataset_batch("timeseries", pd.concat(frames, ignore_index=True))
            forget_series_caches(self.store, result.replaced)
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Use the original Garmin FIT files as the source of series.")
    parser.add_argument("--download", action="store_true", help="download the missing files")
    parser.add_argument("--apply", action="store_true", help="replace stored series, then recompute the metrics")
    parser.add_argument("--ids-file", type=Path, help="activity IDs, one per line (default: all Garmin activities)")
    args = parser.parse_args(argv)

    from core.config import load_config
    from services.garmin_personal_api import GarminPersonalImportService

    config = load_config()
    if args.download and args.ids_file:  # needs no database, so the app can keep running
        ids = args.ids_file.read_text(encoding="utf-8").split()
        client = GarminPersonalImportService(None, config)._build_authenticated_client()  # type: ignore[arg-type]
        errors = GarminOriginalFiles(None, config).download(
            client, ids, on_progress=lambda n, total: print(f"{n}/{total}", flush=True) if n % 25 == 0 else None
        )
        print(f"{len(errors)} error(s)", *errors.items(), sep="\n")
        return 1 if errors else 0

    from core.api import create_core_api
    from core.metrics.fast_rebuild import rebuild_cache_parallel

    api = create_core_api()
    try:
        acts = api.store.read_csv("activities.csv")
        ids = acts.loc[acts["source"] == "garmin", "activityId"].astype(str).tolist()
        files = GarminOriginalFiles(api.store, api.config)
        if args.download:
            client = GarminPersonalImportService(api.store, api.config)._build_authenticated_client()
            print(f"{len(files.download(client, ids))} error(s)")
        if args.apply:
            result = files.replace_series(ids)
            print(
                f"{len(result.replaced)} replaced, {len(result.kept)} already complete, "
                f"{len(result.without_file)} without file"
            )
            rebuild_cache_parallel(api.store, api.config, activity_ids=acts["activityId"].astype(str).tolist())
        return 0
    finally:
        api.close()


if __name__ == "__main__":
    raise SystemExit(main())
