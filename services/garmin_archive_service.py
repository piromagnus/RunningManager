"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Import Garmin Connect GDPR export ZIP archives (or zipped FIT/GPX/TCX files)
into the same storage layout as Garmin API sync (activities.csv,
raw/garmin/{id}.json, timeseries/{id}.csv).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from core.ingestion.dedup import ActivityMatchIndex
from persistence.csv_storage import CsvStorage
from persistence.repositories import ActivitiesRepo
from services.garmin_import_api import GARMIN_PROVIDER, GarminImportService
from services.metrics_service import MetricsComputationService
from utils.config import Config
from utils.strava_merge import merge_activity_row_updates, merge_fill_empty
from utils.strava_track_parser import TIMESERIES_COLUMNS, parse_strava_track_file

LOGGER = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]
ZipSource = Union[bytes, BinaryIO, Path, str]

_TRACK_EXTENSIONS = (".fit", ".fit.gz", ".gpx", ".gpx.gz", ".tcx", ".tcx.gz")
_IGNORED_FIT_MARKERS = ("wellness", "monitoring", "metrics", "sleep", "stress", "hrv")
_ID_TOKEN_RE = re.compile(r"(?<!\d)(\d{6,})(?!\d)")


@dataclass(frozen=True)
class _TrackEntry:
    """Reference to a track file inside the outer ZIP or a nested ZIP."""

    outer_member: str
    inner_member: Optional[str] = None

    @property
    def filename(self) -> str:
        return self.inner_member or self.outer_member

    @property
    def basename(self) -> str:
        return Path(self.filename).name


@dataclass
class GarminArchiveService:
    """Load official Garmin GDPR export ZIPs or zipped FIT/GPX/TCX tracks."""

    storage: CsvStorage
    config: Config

    def __post_init__(self) -> None:
        self.activities = ActivitiesRepo(self.storage)

    def import_garmin_archive(
        self,
        zip_source: ZipSource,
        athlete_id: str,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        """Import activities from a Garmin GDPR ZIP or zipped track archive.

        Uses Garmin Activity ID as ``activityId`` so later Garmin API sync
        merges instead of duplicating. Fills missing artifacts/fields only.

        Returns counts: imported, merged, already_complete, missing_file,
        parse_failed, touched_ids.
        """
        if not athlete_id or not athlete_id.strip():
            raise ValueError("athlete_id must not be empty")

        stats: Dict[str, Any] = {
            "imported": 0,
            "merged": 0,
            "already_complete": 0,
            "duplicates_skipped": 0,
            "missing_file": 0,
            "parse_failed": 0,
            "touched_ids": [],
        }
        touched: List[str] = []
        match_index = ActivityMatchIndex(self.activities.list(athleteId=athlete_id))

        with self._open_zip(zip_source) as zf:
            summaries = self._read_summarized_activities(zf)
            track_entries = self._index_track_entries(zf)
            if not summaries and not track_entries:
                raise RuntimeError(
                    "Archive Garmin invalide: aucun fichier *_summarizedActivities.json "
                    "ni aucune trace FIT/GPX/TCX détectée dans le ZIP."
                )

            tracks_by_id = self._map_tracks_by_activity_id(track_entries)
            items = self._build_import_items(summaries, track_entries, tracks_by_id)
            if not items:
                raise RuntimeError(
                    "Archive Garmin invalide: aucune activité exploitable trouvée."
                )

            total = len(items)
            for index, (activity_id, summary, track_entry) in enumerate(items, start=1):
                label = str((summary or {}).get("name") or activity_id)
                if progress_callback is not None:
                    progress_callback(index, total, label)

                result = self._import_one_activity(
                    zf=zf,
                    athlete_id=athlete_id,
                    activity_id=activity_id,
                    summary=summary,
                    track_entry=track_entry,
                    match_index=match_index,
                )
                status = result["status"]
                canonical_id = str(result.get("canonical_id") or activity_id)
                if result.get("cross_provider_duplicate"):
                    stats["duplicates_skipped"] += 1
                if status == "imported":
                    stats["imported"] += 1
                    touched.append(canonical_id)
                elif status == "merged":
                    stats["merged"] += 1
                    touched.append(canonical_id)
                else:
                    stats["already_complete"] += 1

                if result.get("missing_file"):
                    stats["missing_file"] += 1
                if result.get("parse_failed"):
                    stats["parse_failed"] += 1

        touched = list(dict.fromkeys(touched))
        stats["touched_ids"] = touched
        if touched:
            MetricsComputationService(
                self.storage, config=self.config
            ).recompute_for_activities(touched)
        return stats

    def _import_one_activity(
        self,
        *,
        zf: zipfile.ZipFile,
        athlete_id: str,
        activity_id: str,
        summary: Optional[Dict[str, Any]],
        track_entry: Optional[_TrackEntry],
        match_index: ActivityMatchIndex,
    ) -> Dict[str, Any]:
        had_ts = self._timeseries_exists(activity_id)

        wrote_ts = False
        parse_failed = False
        missing_file = False
        parsed_ts: Optional[pd.DataFrame] = None
        fit_session_meta: Dict[str, Any] = {}

        if track_entry is None:
            if not had_ts:
                missing_file = True
        elif not had_ts or summary is None:
            try:
                track_bytes = self._read_track_bytes(zf, track_entry)
                if summary is None and self._is_fit_filename(track_entry.filename):
                    fit_session_meta = self._extract_fit_session_metadata(track_bytes)
                if not had_ts:
                    parsed_ts = parse_strava_track_file(
                        track_bytes, filename=track_entry.filename
                    )
                    if parsed_ts is None or parsed_ts.empty:
                        parse_failed = True
                        LOGGER.warning(
                            "Failed to parse Garmin track for activity %s (%s)",
                            activity_id,
                            track_entry.filename,
                        )
            except Exception:
                parse_failed = True
                LOGGER.exception(
                    "Error parsing Garmin track for activity %s (%s)",
                    activity_id,
                    track_entry.filename,
                )

        detail = self._build_normalized_detail(
            activity_id=activity_id,
            summary=summary,
            fit_meta=fit_session_meta,
            ts_df=parsed_ts,
            fallback_name=track_entry.basename if track_entry else activity_id,
        )

        # Check cross-provider duplicate (e.g. same workout already imported from Strava)
        candidate_row = self._build_activity_row(
            athlete_id=athlete_id,
            detail=detail,
            has_timeseries=False,
            raw_path=self.config.data_dir / "raw" / GARMIN_PROVIDER / f"{activity_id}.json",
        )
        dup_id = match_index.find_duplicate(
            candidate_row,
            extra_start_times=(detail.get("start_date"), detail.get("start_date_local")),
        )
        cross_provider_duplicate = dup_id is not None and dup_id != activity_id
        target_id = dup_id if cross_provider_duplicate else activity_id

        if parsed_ts is not None and not parsed_ts.empty and not self._timeseries_exists(target_id):
            wrote_ts = self._save_timeseries_dataframe(target_id, parsed_ts)

        raw_changed = False
        if cross_provider_duplicate:
            raw_path = self.config.data_dir / "raw" / GARMIN_PROVIDER / f"{activity_id}.json"
            merged_detail = detail
        else:
            merged_detail, raw_path, raw_changed = self._merge_and_save_raw(
                activity_id, detail
            )

        has_timeseries = self._timeseries_exists(target_id)
        created, row_merged = self._upsert_activity_row(
            athlete_id=athlete_id,
            detail=merged_detail,
            has_timeseries=has_timeseries,
            raw_path=raw_path,
            target_id=target_id,
            cross_provider_duplicate=cross_provider_duplicate,
            match_index=match_index,
        )

        changed = created or row_merged or raw_changed or wrote_ts
        if created:
            status = "imported"
        elif changed:
            status = "merged"
        else:
            status = "already_complete"

        return {
            "status": status,
            "canonical_id": target_id,
            "cross_provider_duplicate": cross_provider_duplicate,
            "missing_file": missing_file,
            "parse_failed": parse_failed,
            "has_timeseries": has_timeseries,
        }

    @staticmethod
    def _open_zip(zip_source: ZipSource) -> zipfile.ZipFile:
        if isinstance(zip_source, (str, Path)):
            return zipfile.ZipFile(zip_source, "r")
        if isinstance(zip_source, bytes):
            return zipfile.ZipFile(io.BytesIO(zip_source), "r")
        return zipfile.ZipFile(zip_source, "r")

    def _read_summarized_activities(
        self, zf: zipfile.ZipFile
    ) -> Dict[str, Dict[str, Any]]:
        """Read Garmin GDPR *_summarizedActivities.json files indexed by activityId."""
        summaries: Dict[str, Dict[str, Any]] = {}
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            lower = Path(name).name.lower()
            if not (
                lower.endswith("summarizedactivities.json")
                or ("summarizedactivities" in lower and lower.endswith(".json"))
            ):
                continue
            try:
                payload = json.loads(zf.read(name).decode("utf-8-sig", errors="replace"))
            except Exception:
                LOGGER.warning("Skipping unreadable Garmin JSON %s", name)
                continue

            for item in self._extract_summary_records(payload):
                activity_id = self._extract_activity_id_from_dict(item)
                if not activity_id:
                    continue
                if activity_id in summaries:
                    summaries[activity_id] = merge_fill_empty(summaries[activity_id], item)
                else:
                    summaries[activity_id] = item
        return summaries

    @staticmethod
    def _extract_summary_records(payload: Any) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        if isinstance(payload, list):
            for entry in payload:
                if isinstance(entry, dict) and isinstance(
                    entry.get("summarizedActivitiesExport"), list
                ):
                    records.extend(
                        rec
                        for rec in entry["summarizedActivitiesExport"]
                        if isinstance(rec, dict)
                    )
                elif isinstance(entry, dict) and (
                    "activityId" in entry or "activity_id" in entry
                ):
                    records.append(entry)
        elif isinstance(payload, dict):
            if isinstance(payload.get("summarizedActivitiesExport"), list):
                records.extend(
                    rec
                    for rec in payload["summarizedActivitiesExport"]
                    if isinstance(rec, dict)
                )
            elif "activityId" in payload or "activity_id" in payload:
                records.append(payload)
        return records

    def _index_track_entries(self, zf: zipfile.ZipFile) -> List[_TrackEntry]:
        """Discover activity track files at top-level or inside 1-level nested ZIPs."""
        entries: List[_TrackEntry] = []
        for name in zf.namelist():
            if name.endswith("/") or self._is_macos_metadata(name):
                continue
            lower = name.lower()
            if self._is_activity_track_name(lower):
                entries.append(_TrackEntry(outer_member=name))
            elif lower.endswith(".zip"):
                try:
                    nested_bytes = zf.read(name)
                    with zipfile.ZipFile(io.BytesIO(nested_bytes), "r") as nested:
                        for inner in nested.namelist():
                            if inner.endswith("/") or self._is_macos_metadata(inner):
                                continue
                            if self._is_activity_track_name(inner.lower()):
                                entries.append(
                                    _TrackEntry(outer_member=name, inner_member=inner)
                                )
                except zipfile.BadZipFile:
                    LOGGER.warning("Skipping invalid nested ZIP %s", name)
        return entries

    @staticmethod
    def _is_macos_metadata(name: str) -> bool:
        parts = Path(name).parts
        return any(part == "__MACOSX" for part in parts) or Path(name).name.startswith("._")

    @staticmethod
    def _is_activity_track_name(lower_name: str) -> bool:
        if not lower_name.endswith(_TRACK_EXTENSIONS):
            return False
        base = Path(lower_name).name
        if base.endswith((".fit", ".fit.gz")) and any(
            marker in base for marker in _IGNORED_FIT_MARKERS
        ):
            return False
        return True

    @staticmethod
    def _is_fit_filename(name: str) -> bool:
        lower = name.lower()
        return lower.endswith(".fit") or lower.endswith(".fit.gz")

    def _map_tracks_by_activity_id(
        self, entries: List[_TrackEntry]
    ) -> Dict[str, _TrackEntry]:
        mapping: Dict[str, _TrackEntry] = {}
        for entry in entries:
            activity_id = self._extract_activity_id_from_filename(entry.filename)
            if not activity_id:
                continue
            # Prefer FIT over GPX/TCX if multiple tracks exist for same ID
            existing = mapping.get(activity_id)
            if existing is None or (
                not self._is_fit_filename(existing.filename)
                and self._is_fit_filename(entry.filename)
            ):
                mapping[activity_id] = entry
        return mapping

    def _build_import_items(
        self,
        summaries: Dict[str, Dict[str, Any]],
        track_entries: List[_TrackEntry],
        tracks_by_id: Dict[str, _TrackEntry],
    ) -> List[Tuple[str, Optional[Dict[str, Any]], Optional[_TrackEntry]]]:
        items: List[Tuple[str, Optional[Dict[str, Any]], Optional[_TrackEntry]]] = []
        used_entries: set[_TrackEntry] = set()

        for activity_id, summary in summaries.items():
            entry = tracks_by_id.get(activity_id)
            if entry is not None:
                used_entries.add(entry)
            items.append((activity_id, summary, entry))

        seen_ids = set(summaries.keys())
        for entry in track_entries:
            if entry in used_entries:
                continue
            activity_id = self._extract_activity_id_from_filename(entry.filename)
            if not activity_id:
                digest = hashlib.sha1(entry.filename.encode("utf-8")).hexdigest()[:12]
                activity_id = f"garmin_{digest}"
            if activity_id in seen_ids:
                continue
            seen_ids.add(activity_id)
            items.append((activity_id, None, entry))
        return items

    @staticmethod
    def _read_track_bytes(zf: zipfile.ZipFile, entry: _TrackEntry) -> bytes:
        if entry.inner_member is None:
            return zf.read(entry.outer_member)
        nested_bytes = zf.read(entry.outer_member)
        with zipfile.ZipFile(io.BytesIO(nested_bytes), "r") as nested:
            return nested.read(entry.inner_member)

    @staticmethod
    def _extract_activity_id_from_dict(record: Dict[str, Any]) -> str:
        raw = record.get("activityId") or record.get("activity_id") or record.get("id")
        if raw is None:
            return ""
        try:
            numeric = int(raw)
            return str(numeric) if numeric > 0 else ""
        except (TypeError, ValueError):
            text = str(raw).strip()
            return text

    @staticmethod
    def _extract_activity_id_from_filename(filename: str) -> str:
        stem = Path(filename).name
        for suffix in (".gz", ".fit", ".gpx", ".tcx", ".zip"):
            if stem.lower().endswith(suffix):
                stem = stem[: -len(suffix)]
        matches = _ID_TOKEN_RE.findall(stem)
        if not matches:
            return ""
        # Garmin filenames like "<email>_12345678901_ACTIVITY" or "12345678901"
        return max(matches, key=len)

    def _build_normalized_detail(
        self,
        *,
        activity_id: str,
        summary: Optional[Dict[str, Any]],
        fit_meta: Dict[str, Any],
        ts_df: Optional[pd.DataFrame],
        fallback_name: str,
    ) -> Dict[str, Any]:
        if summary is not None:
            return self._normalize_gdpr_summary(activity_id, summary)

        ts_meta = self._derive_metadata_from_timeseries(ts_df)
        merged_meta = merge_fill_empty(fit_meta, ts_meta)
        sport = GarminImportService._normalize_sport_type(
            str(merged_meta.get("sport_type") or "RUN")
        )
        start_iso = merged_meta.get("start_date")
        clean_name = Path(fallback_name).stem
        if clean_name.lower().endswith((".fit", ".gpx", ".tcx")):
            clean_name = Path(clean_name).stem

        return {
            "id": activity_id,
            "name": str(merged_meta.get("name") or clean_name or activity_id),
            "sport_type": sport,
            "start_date": start_iso,
            "start_date_local": start_iso,
            "distance": merged_meta.get("distance"),
            "elapsed_time": merged_meta.get("elapsed_time"),
            "moving_time": merged_meta.get("moving_time") or merged_meta.get("elapsed_time"),
            "total_elevation_gain": merged_meta.get("total_elevation_gain"),
            "average_heartrate": merged_meta.get("average_heartrate"),
            "max_heartrate": merged_meta.get("max_heartrate"),
            "map": {},
        }

    def _normalize_gdpr_summary(
        self, activity_id: str, record: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Normalize a Garmin GDPR summarizedActivitiesExport record.

        Garmin GDPR summarized JSON encodes distances/elevations in centimeters
        and durations in milliseconds; standard API JSON uses meters and seconds.
        """
        is_gdpr_units = self._is_gdpr_summary_record(record)
        activity_type = record.get("activityTypeDTO")
        type_key = (
            activity_type.get("typeKey") if isinstance(activity_type, dict) else None
        )
        raw_sport = str(
            type_key
            or record.get("activityType")
            or record.get("sportType")
            or ""
        )
        sport = GarminImportService._normalize_sport_type(raw_sport)

        distance_raw = GarminImportService._first_number(
            record, "distance", "distanceInMeters"
        )
        elevation_raw = GarminImportService._first_number(
            record, "elevationGain", "totalElevationGain", "total_elevation_gain"
        )
        elapsed_raw = GarminImportService._first_number(
            record, "elapsedDuration", "duration", "elapsed_time"
        )
        moving_raw = GarminImportService._first_number(
            record, "movingDuration", "duration", "moving_time"
        )

        if is_gdpr_units:
            distance_m = distance_raw / 100.0 if distance_raw is not None else None
            elevation_m = elevation_raw / 100.0 if elevation_raw is not None else None
            elapsed_s = elapsed_raw / 1000.0 if elapsed_raw is not None else None
            moving_s = moving_raw / 1000.0 if moving_raw is not None else elapsed_s
        else:
            distance_m = distance_raw
            elevation_m = elevation_raw
            elapsed_s = elapsed_raw
            moving_s = moving_raw if moving_raw is not None else elapsed_s

        start_gmt = self._format_timestamp(
            record.get("startTimeGmt")
            or record.get("startTimeGMT")
            or record.get("beginTimestamp")
            or record.get("start_date")
        )
        start_local = (
            self._format_timestamp(
                record.get("startTimeLocal") or record.get("start_date_local")
            )
            or start_gmt
        )

        avg_hr = GarminImportService._first_number(
            record, "avgHr", "averageHR", "averageHeartRate", "average_heartrate"
        )
        max_hr = GarminImportService._first_number(
            record, "maxHr", "maxHR", "maxHeartRate", "max_heartrate"
        )
        name = record.get("name") or record.get("activityName") or activity_id

        return {
            "id": activity_id,
            "name": str(name),
            "sport_type": sport,
            "start_date": start_gmt,
            "start_date_local": start_local,
            "distance": distance_m,
            "elapsed_time": elapsed_s,
            "moving_time": moving_s,
            "total_elevation_gain": elevation_m,
            "average_heartrate": avg_hr,
            "max_heartrate": max_hr,
            "map": {},
        }

    @staticmethod
    def _is_gdpr_summary_record(record: Dict[str, Any]) -> bool:
        """Detect Garmin GDPR summarizedActivitiesExport unit convention (cm & ms)."""
        if "activityTypeDTO" in record:
            return False
        gdpr_markers = (
            "beginTimestamp",
            "startTimeGmt",
            "elapsedDuration",
            "avgHr",
            "maxHr",
        )
        return any(marker in record for marker in gdpr_markers)

    @staticmethod
    def _format_timestamp(value: Any) -> Optional[str]:
        parsed = GarminImportService._parse_datetime(value)
        if parsed is None:
            return None
        return parsed.isoformat()

    @staticmethod
    def _extract_fit_session_metadata(raw_bytes: bytes) -> Dict[str, Any]:
        """Read summary metadata from a FIT file's session message."""
        if raw_bytes[:2] == b"\x1f\x8b":
            try:
                raw_bytes = gzip.decompress(raw_bytes)
            except Exception:
                return {}
        try:
            from fitparse import FitFile
        except ImportError:
            return {}

        try:
            fitfile = FitFile(io.BytesIO(raw_bytes))
            for session in fitfile.get_messages("session"):
                fields = {f.name: f.value for f in session if f.value is not None}
                sport = str(fields.get("sport") or "").strip().lower()
                sub_sport = str(fields.get("sub_sport") or "").strip().lower()
                if sub_sport == "trail" and sport == "running":
                    sport_key = "trail_running"
                elif sub_sport and sub_sport != "generic":
                    sport_key = f"{sub_sport}_{sport}" if sport else sub_sport
                else:
                    sport_key = sport or "running"

                start_raw = fields.get("start_time") or fields.get("timestamp")
                start_iso = GarminArchiveService._format_timestamp(start_raw)
                return {
                    "sport_type": sport_key,
                    "start_date": start_iso,
                    "distance": _safe_float(fields.get("total_distance")),
                    "elapsed_time": _safe_float(fields.get("total_elapsed_time")),
                    "moving_time": _safe_float(
                        fields.get("total_timer_time") or fields.get("total_elapsed_time")
                    ),
                    "total_elevation_gain": _safe_float(fields.get("total_ascent")),
                    "average_heartrate": _safe_float(fields.get("avg_heart_rate")),
                    "max_heartrate": _safe_float(fields.get("max_heart_rate")),
                }
        except Exception:
            LOGGER.debug("Could not extract FIT session metadata", exc_info=True)
        return {}

    @staticmethod
    def _derive_metadata_from_timeseries(
        ts_df: Optional[pd.DataFrame],
    ) -> Dict[str, Any]:
        if ts_df is None or ts_df.empty:
            return {}

        meta: Dict[str, Any] = {}
        timestamps = pd.to_datetime(ts_df.get("timestamp"), utc=True, errors="coerce").dropna()
        if not timestamps.empty:
            meta["start_date"] = timestamps.iloc[0].to_pydatetime().isoformat()
            if len(timestamps) >= 2:
                elapsed = float((timestamps.iloc[-1] - timestamps.iloc[0]).total_seconds())
                if elapsed > 0:
                    meta["elapsed_time"] = elapsed
                    meta["moving_time"] = elapsed

        if "hr" in ts_df.columns:
            hr = pd.to_numeric(ts_df["hr"], errors="coerce").dropna()
            hr = hr[hr > 0]
            if not hr.empty:
                meta["average_heartrate"] = float(hr.mean())
                meta["max_heartrate"] = float(hr.max())

        if "elevationM" in ts_df.columns:
            elev = pd.to_numeric(ts_df["elevationM"], errors="coerce").dropna()
            if len(elev) >= 2:
                diffs = elev.diff()
                ascent = float(diffs[diffs > 0].sum())
                meta["total_elevation_gain"] = ascent

        if {"lat", "lon"}.issubset(ts_df.columns):
            coords = ts_df[["lat", "lon"]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(coords) >= 2:
                lat1 = np.radians(coords["lat"].to_numpy()[:-1])
                lat2 = np.radians(coords["lat"].to_numpy()[1:])
                dlat = lat2 - lat1
                dlon = np.radians(
                    coords["lon"].to_numpy()[1:] - coords["lon"].to_numpy()[:-1]
                )
                a = (
                    np.sin(dlat / 2.0) ** 2
                    + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
                )
                dist_m = float(
                    np.sum(6371000.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))
                )
                if math.isfinite(dist_m) and dist_m > 0:
                    meta["distance"] = dist_m
        return meta

    def _merge_and_save_raw(
        self, activity_id: str, incoming: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Path, bool]:
        raw_dir = self.config.data_dir / "raw" / GARMIN_PROVIDER
        raw_dir.mkdir(parents=True, exist_ok=True)
        path = raw_dir / f"{activity_id}.json"

        existing: Optional[Dict[str, Any]] = None
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = None

        if existing is None:
            merged = dict(incoming)
            changed = True
        else:
            merged = merge_fill_empty(existing, incoming)
            changed = merged != existing

        if changed or not path.exists():
            path.write_text(
                json.dumps(merged, ensure_ascii=False), encoding="utf-8"
            )
        return merged, path, changed

    def _timeseries_exists(self, activity_id: str) -> bool:
        if hasattr(self.storage, "read_activity_dataset"):
            try:
                ds = self.storage.read_activity_dataset("timeseries", str(activity_id))
                if ds is not None and not ds.empty:
                    return True
            except Exception:
                pass
        path = self.config.timeseries_dir / f"{activity_id}.csv"
        return path.exists() and path.stat().st_size > 0

    def _save_timeseries_dataframe(self, activity_id: str, df: pd.DataFrame) -> bool:
        if df.empty:
            return False
        ordered = df.copy()
        for col in TIMESERIES_COLUMNS:
            if col not in ordered.columns:
                ordered[col] = None
        ordered = ordered[TIMESERIES_COLUMNS]
        if hasattr(self.storage, "write_activity_dataset"):
            self.storage.write_activity_dataset("timeseries", str(activity_id), ordered)
        path = self.config.timeseries_dir / f"{activity_id}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered.to_csv(path, index=False)
        return True

    def _build_activity_row(
        self,
        *,
        athlete_id: str,
        detail: Dict[str, Any],
        has_timeseries: bool,
        raw_path: Path,
    ) -> Dict[str, Any]:
        activity_id = str(detail["id"])
        distance_m = detail.get("distance")
        return {
            "activityId": activity_id,
            "athleteId": athlete_id,
            "source": GARMIN_PROVIDER,
            "sportType": detail.get("sport_type", ""),
            "name": detail.get("name", ""),
            "startTime": detail.get("start_date_local") or detail.get("start_date"),
            "distanceKm": float(distance_m) / 1000.0 if distance_m is not None else None,
            "elapsedSec": detail.get("elapsed_time"),
            "movingSec": detail.get("moving_time"),
            "ascentM": detail.get("total_elevation_gain"),
            "avgHr": detail.get("average_heartrate"),
            "maxHr": detail.get("max_heartrate"),
            "hasTimeseries": has_timeseries,
            "polyline": None,
            "rawJsonPath": self._relative_to_data_dir(raw_path),
        }

    def _upsert_activity_row(
        self,
        *,
        athlete_id: str,
        detail: Dict[str, Any],
        has_timeseries: bool,
        raw_path: Path,
        target_id: Optional[str] = None,
        cross_provider_duplicate: bool = False,
        match_index: Optional[ActivityMatchIndex] = None,
    ) -> Tuple[bool, bool]:
        activity_id = str(target_id or detail["id"])
        incoming_row = self._build_activity_row(
            athlete_id=athlete_id,
            detail=detail,
            has_timeseries=has_timeseries,
            raw_path=raw_path,
        )

        existing = self.activities.get(activity_id)
        if existing is None:
            self.activities.create(incoming_row)
            if match_index is not None:
                match_index.add(incoming_row)
            return True, False

        updates = merge_activity_row_updates(existing, incoming_row)
        if cross_provider_duplicate:
            updates.pop("source", None)
            updates.pop("rawJsonPath", None)
        if not updates:
            return False, False

        updated_row = dict(existing)
        updated_row.update(updates)
        updated_row["activityId"] = activity_id
        self.activities.update(activity_id, updated_row)
        return False, True

    def _relative_to_data_dir(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.config.data_dir))
        except ValueError:
            return str(path)


def _safe_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
