"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

High-performance DuckDB + Parquet ZSTD data store for RunningManager.

Replaces thousands of fragmented CSV files with:
- One embedded DuckDB file (`running_manager.duckdb`) for ACID relational tables,
  module activation settings, and fast incremental deltas.
- Sorted ZSTD-compressed Parquet datasets under `parquet/` for high-volume
  per-activity timeseries (`timeseries`, `metrics_ts`, `laps`, `hr_zones`,
  `speed_profil`).
- Idempotent auto-migration from legacy CSV files (read-only on original CSVs)
  and portable dot-decimal CSV export (excluding secrets/tokens).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import duckdb
import pandas as pd

LOGGER = logging.getLogger(__name__)

# Canonical relational CSV filename -> DuckDB table name
TABLE_FILE_MAP: Dict[str, str] = {
    "athlete.csv": "athlete",
    "settings.csv": "settings",
    "tokens.csv": "tokens",
    "thresholds.csv": "thresholds",
    "activities.csv": "activities",
    "activities_metrics.csv": "activities_metrics",
    "daily_metrics.csv": "daily_metrics",
    "weekly_metrics.csv": "weekly_metrics",
    "planned_sessions.csv": "planned_sessions",
    "planned_metrics.csv": "planned_metrics",
    "links.csv": "links",
    "templates.csv": "templates",
    "session_templates.csv": "session_templates",
    "races.csv": "races",
    "race-pacing-link.csv": "race_pacing_link",
    "activity_metadata_state.csv": "activity_metadata_state",
    "climb_exclusions.csv": "climb_exclusions",
}

REVERSE_TABLE_FILE_MAP: Dict[str, str] = {v: k for k, v in TABLE_FILE_MAP.items()}

# High-volume per-activity directories stored as Parquet ZSTD + DuckDB delta
PARQUET_DATASETS: Dict[str, str] = {
    "timeseries": "timeseries",
    "metrics_ts": "metrics_ts",
    "laps": "laps",
    "hr_zones": "hr_zones",
    "speed_profil": "speed_profil",
    "climbs": "climbs",
    "route_fingerprints": "route_fingerprints",
}

# Tables excluded from portable CSV exports (contain secrets)
SECRET_TABLES = frozenset({"tokens"})


def _normalize_relative(relative: str | Path) -> str:
    return str(relative).replace("\\", "/").lstrip("./")


def _safe_sql_ident(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


class DuckDBStore:
    """Thread-safe embedded DuckDB + Parquet ZSTD store with CSV compatibility."""

    def __init__(self, base_dir: Path, *, db_filename: str = "running_manager.duckdb") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / db_filename
        self.parquet_dir = self.base_dir / "parquet"
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = duckdb.connect(str(self.db_path))
        self._conn.execute("SET threads = 4")
        self._table_cache: Optional[set[str]] = None
        self._columns_cache: Dict[str, set[str]] = {}
        self._init_meta_tables()

    def _invalidate_schema_cache(self) -> None:
        self._table_cache = None
        self._columns_cache.clear()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _cursor(self) -> Iterator[duckdb.DuckDBPyConnection]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
            finally:
                cur.close()

    def _init_meta_tables(self) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS _meta_versions (
                    key VARCHAR PRIMARY KEY,
                    version BIGINT DEFAULT 0,
                    updated_at TIMESTAMPTZ DEFAULT now()
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS module_settings (
                    module_id VARCHAR PRIMARY KEY,
                    enabled BOOLEAN NOT NULL DEFAULT TRUE,
                    config_json VARCHAR DEFAULT '{}'
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS _app_flags (
                    key VARCHAR PRIMARY KEY,
                    value VARCHAR NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_events (
                    event_id VARCHAR PRIMARY KEY,
                    ts_utc TIMESTAMPTZ NOT NULL DEFAULT now(),
                    session_id VARCHAR NOT NULL DEFAULT '',
                    category VARCHAR NOT NULL,
                    module_id VARCHAR NOT NULL DEFAULT 'core',
                    feature VARCHAR NOT NULL,
                    action VARCHAR NOT NULL,
                    status VARCHAR NOT NULL DEFAULT 'ok',
                    duration_ms DOUBLE,
                    athlete_id VARCHAR DEFAULT '',
                    metadata_json VARCHAR DEFAULT '{}'
                )
                """
            )

    # ------------------------------------------------------------------
    # Version tracking (for surgical Streamlit cache invalidation)
    # ------------------------------------------------------------------
    def bump_version(self, key: str = "global") -> int:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO _meta_versions (key, version, updated_at)
                VALUES (?, 1, now())
                ON CONFLICT (key) DO UPDATE
                SET version = _meta_versions.version + 1, updated_at = now()
                """,
                [key],
            )
            if key != "global":
                cur.execute(
                    """
                    INSERT INTO _meta_versions (key, version, updated_at)
                    VALUES ('global', 1, now())
                    ON CONFLICT (key) DO UPDATE
                    SET version = _meta_versions.version + 1, updated_at = now()
                    """
                )
            row = cur.execute("SELECT version FROM _meta_versions WHERE key = ?", [key]).fetchone()
            return int(row[0]) if row else 0

    def data_version(self, key: str = "global") -> int:
        with self._cursor() as cur:
            row = cur.execute("SELECT version FROM _meta_versions WHERE key = ?", [key]).fetchone()
            return int(row[0]) if row else 0

    # ------------------------------------------------------------------
    # Module settings (enable/disable toggles persisted in DuckDB)
    # ------------------------------------------------------------------
    def get_module_states(self) -> Dict[str, bool]:
        with self._cursor() as cur:
            rows = cur.execute("SELECT module_id, enabled FROM module_settings").fetchall()
            return {str(mid): bool(en) for mid, en in rows}

    def set_module_enabled(self, module_id: str, enabled: bool) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO module_settings (module_id, enabled, config_json)
                VALUES (?, ?, '{}')
                ON CONFLICT (module_id) DO UPDATE SET enabled = excluded.enabled
                """,
                [module_id, bool(enabled)],
            )
            self.bump_version("module_settings")

    def get_module_config(self, module_id: str) -> Dict[str, Any]:
        with self._cursor() as cur:
            row = cur.execute(
                "SELECT config_json FROM module_settings WHERE module_id = ?",
                [module_id],
            ).fetchone()
            if not row or not row[0]:
                return {}
            try:
                loaded = json.loads(row[0])
                return loaded if isinstance(loaded, dict) else {}
            except Exception:
                return {}

    # ------------------------------------------------------------------
    # App flags & Action Telemetry storage (excluded from CSV exports)
    # ------------------------------------------------------------------
    def get_app_flag(self, key: str, default: str = "") -> str:
        with self._cursor() as cur:
            row = cur.execute("SELECT value FROM _app_flags WHERE key = ?", [key]).fetchone()
            return str(row[0]) if row and row[0] is not None else default

    def set_app_flag(self, key: str, value: str) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO _app_flags (key, value)
                VALUES (?, ?)
                ON CONFLICT (key) DO UPDATE SET value = excluded.value
                """,
                [key, str(value)],
            )

    def append_telemetry_event(
        self,
        *,
        event_id: str,
        ts_utc: str,
        session_id: str,
        category: str,
        module_id: str,
        feature: str,
        action: str,
        status: str = "ok",
        duration_ms: Optional[float] = None,
        athlete_id: str = "",
        metadata_json: str = "{}",
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO telemetry_events (
                    event_id, ts_utc, session_id, category, module_id,
                    feature, action, status, duration_ms, athlete_id, metadata_json
                )
                VALUES (?, CAST(? AS TIMESTAMPTZ), ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    event_id,
                    ts_utc,
                    session_id,
                    category,
                    module_id,
                    feature,
                    action,
                    status,
                    duration_ms,
                    athlete_id,
                    metadata_json,
                ],
            )

    def query_telemetry_events(
        self,
        *,
        since_utc: Optional[str] = None,
        module_id: Optional[str] = None,
        category: Optional[str] = None,
        status: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        clauses: List[str] = []
        params: List[Any] = []
        if since_utc:
            clauses.append("ts_utc >= CAST(? AS TIMESTAMPTZ)")
            params.append(since_utc)
        if module_id:
            clauses.append("module_id = ?")
            params.append(module_id)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = f"LIMIT {int(limit)}" if limit is not None and int(limit) > 0 else ""
        sql = (
            "SELECT event_id, ts_utc, session_id, category, module_id, feature, "
            f"action, status, duration_ms, athlete_id, metadata_json "
            f"FROM telemetry_events {where} ORDER BY ts_utc DESC {lim}"
        )
        with self._cursor() as cur:
            return cur.execute(sql, params).df()

    def purge_telemetry_events(self, *, older_than_utc: Optional[str] = None) -> int:
        with self._cursor() as cur:
            if older_than_utc:
                before = cur.execute(
                    "SELECT COUNT(*) FROM telemetry_events WHERE ts_utc < CAST(? AS TIMESTAMPTZ)",
                    [older_than_utc],
                ).fetchone()
                cur.execute(
                    "DELETE FROM telemetry_events WHERE ts_utc < CAST(? AS TIMESTAMPTZ)",
                    [older_than_utc],
                )
            else:
                before = cur.execute("SELECT COUNT(*) FROM telemetry_events").fetchone()
                cur.execute("DELETE FROM telemetry_events")
            return int(before[0]) if before else 0

    def set_module_config(self, module_id: str, config: Dict[str, Any]) -> None:
        payload = json.dumps(config, ensure_ascii=False)
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO module_settings (module_id, enabled, config_json)
                VALUES (?, TRUE, ?)
                ON CONFLICT (module_id) DO UPDATE SET config_json = excluded.config_json
                """,
                [module_id, payload],
            )
            self.bump_version("module_settings")

    # ------------------------------------------------------------------
    # Core SQL / Table operations
    # ------------------------------------------------------------------
    def table_exists(self, table: str) -> bool:
        safe = _safe_sql_ident(table)
        with self._lock:
            if self._table_cache is None:
                with self._cursor() as cur:
                    rows = cur.execute(
                        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
                    ).fetchall()
                self._table_cache = {str(r[0]) for r in rows}
            return safe in self._table_cache

    def table_columns(self, table: str) -> set[str]:
        safe = _safe_sql_ident(table)
        with self._lock:
            if safe not in self._columns_cache:
                if not self.table_exists(safe):
                    return set()
                with self._cursor() as cur:
                    rows = cur.execute(f'DESCRIBE "{safe}"').fetchall()
                self._columns_cache[safe] = {str(r[0]) for r in rows}
            return set(self._columns_cache[safe])

    def query_df(self, sql: str, params: Optional[Sequence[Any]] = None) -> pd.DataFrame:
        with self._cursor() as cur:
            if params is not None:
                return cur.sql(sql, params=list(params)).to_arrow_table().to_pandas()
            return cur.sql(sql).to_arrow_table().to_pandas()

    def execute(self, sql: str, params: Optional[Sequence[Any]] = None) -> None:
        with self._cursor() as cur:
            if params is not None:
                cur.execute(sql, list(params))
            else:
                cur.execute(sql)

    def read_table(self, table: str) -> pd.DataFrame:
        safe = _safe_sql_ident(table)
        if not self.table_exists(safe):
            return pd.DataFrame()
        with self._cursor() as cur:
            return cur.sql(f'SELECT * FROM "{safe}"').to_arrow_table().to_pandas()

    def write_table(self, table: str, df: pd.DataFrame) -> None:
        safe = _safe_sql_ident(table)
        clean = self._prepare_df_for_duckdb(df)
        if safe == "activities" and not clean.empty and "startTime" in clean.columns:
            from core.time import parse_timestamps_series

            if "startTimeUtc" not in clean.columns:
                clean["startTimeUtc"] = parse_timestamps_series(clean["startTime"])
            else:
                missing_utc = clean["startTimeUtc"].isna() & clean["startTime"].notna()
                if missing_utc.any():
                    clean["startTimeUtc"] = parse_timestamps_series(clean["startTime"])
        with self._cursor() as cur:
            if clean.empty and len(clean.columns) == 0:
                cur.execute(f'DROP TABLE IF EXISTS "{safe}"')
            else:
                cur.register("_tmp_write_df", clean)
                try:
                    cur.execute(f'CREATE OR REPLACE TABLE "{safe}" AS SELECT * FROM _tmp_write_df')
                finally:
                    cur.unregister("_tmp_write_df")
            self._invalidate_schema_cache()
            self.bump_version(safe)

    def upsert_table(self, table: str, key_cols: List[str], row: Dict[str, Any]) -> None:
        df = self.read_table(table)
        if df.empty:
            self.write_table(table, pd.DataFrame([row]))
            return

        mask = pd.Series([True] * len(df), index=df.index)
        for key in key_cols:
            if key not in df.columns:
                mask &= False
            else:
                mask &= df[key].astype(str) == str(row[key])

        if mask.any():
            idx = df.index[mask][0]
            for k, v in row.items():
                if k not in df.columns:
                    df[k] = pd.Series([None] * len(df), index=df.index, dtype="object")
                elif isinstance(v, str) and not (
                    pd.api.types.is_object_dtype(df[k].dtype) or pd.api.types.is_string_dtype(df[k].dtype)
                ):
                    df[k] = df[k].astype("object")
                df.at[idx, k] = v
            self.write_table(table, df)
        else:
            for k, v in row.items():
                if k not in df.columns:
                    df[k] = pd.Series([None] * len(df), index=df.index, dtype="object")
                elif isinstance(v, str) and not (
                    pd.api.types.is_object_dtype(df[k].dtype) or pd.api.types.is_string_dtype(df[k].dtype)
                ):
                    df[k] = df[k].astype("object")
            df.loc[len(df)] = row
            self.write_table(table, df)

    @staticmethod
    def _prepare_df_for_duckdb(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        out = df.copy()
        # Normalize mixed object columns safely so PyArrow/DuckDB conversion never fails
        for col in out.columns:
            if out[col].dtype == "object":
                non_null = out[col].dropna()
                if not non_null.empty:
                    types = {type(v) for v in non_null}
                    if len(types) > 1:
                        out[col] = out[col].map(
                            lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
                        )
        return out

    # ------------------------------------------------------------------
    # High-volume Parquet ZSTD + DuckDB delta datasets (timeseries, etc.)
    # ------------------------------------------------------------------
    def parquet_path(self, dataset: str) -> Path:
        safe = _safe_sql_ident(dataset)
        return self.parquet_dir / f"{safe}.parquet"

    def _delta_table_name(self, dataset: str) -> str:
        return f"_delta_{_safe_sql_ident(dataset)}"

    def read_activity_dataset(self, dataset: str, activity_id: str) -> pd.DataFrame:
        """Read one activity's rows from delta (if updated) else Parquet ZSTD."""
        aid = str(activity_id)
        delta_tbl = self._delta_table_name(dataset)
        with self._cursor() as cur:
            if self.table_exists(delta_tbl):
                delta_df = (
                    cur.sql(
                        f'SELECT * EXCLUDE (activityId) FROM "{delta_tbl}" WHERE activityId = ?',
                        params=[aid],
                    )
                    .to_arrow_table()
                    .to_pandas()
                )
                if not delta_df.empty:
                    return delta_df
            pq_file = self.parquet_path(dataset)
            if pq_file.exists():
                return (
                    cur.sql(
                        "SELECT * EXCLUDE (activityId) FROM read_parquet(?) WHERE activityId = ?",
                        params=[str(pq_file), aid],
                    )
                    .to_arrow_table()
                    .to_pandas()
                )
        # Fallback to legacy CSV on disk if not yet migrated
        legacy_csv = self.base_dir / dataset / f"{aid}.csv"
        if legacy_csv.exists():
            try:
                return pd.read_csv(legacy_csv)
            except Exception:
                return pd.DataFrame()
        return pd.DataFrame()

    def read_activity_dataset_batch(
        self,
        dataset: str,
        activity_ids: Sequence[str],
        *,
        columns: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Vectorized batch read of N activities in a single DuckDB Parquet query."""
        ids = [str(aid) for aid in activity_ids if str(aid)]
        if not ids:
            return pd.DataFrame()

        col_expr = "*"
        if columns:
            needed = list(dict.fromkeys(["activityId", *columns]))
            col_expr = ", ".join(f'"{c}"' for c in needed)

        delta_tbl = self._delta_table_name(dataset)
        pq_file = self.parquet_path(dataset)
        frames: list[pd.DataFrame] = []
        covered_ids: set[str] = set()

        with self._cursor() as cur:
            if self.table_exists(delta_tbl):
                delta_df = (
                    cur.sql(
                        f'SELECT {col_expr} FROM "{delta_tbl}" WHERE activityId IN (SELECT unnest(?))',
                        params=[ids],
                    )
                    .to_arrow_table()
                    .to_pandas()
                )
                if not delta_df.empty:
                    covered_ids.update(delta_df["activityId"].astype(str).unique())
                    frames.append(delta_df)

            remaining = [aid for aid in ids if aid not in covered_ids]
            if remaining and pq_file.exists():
                pq_df = (
                    cur.sql(
                        f"SELECT {col_expr} FROM read_parquet(?) WHERE activityId IN (SELECT unnest(?))",
                        params=[str(pq_file), remaining],
                    )
                    .to_arrow_table()
                    .to_pandas()
                )
                if not pq_df.empty:
                    frames.append(pq_df)

        if not frames:
            return pd.DataFrame()
        return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)

    def write_activity_dataset(self, dataset: str, activity_id: str, df: pd.DataFrame) -> None:
        """Write/replace one activity's rows into the fast DuckDB delta table."""
        aid = str(activity_id)
        delta_tbl = self._delta_table_name(dataset)
        clean = self._prepare_df_for_duckdb(df)
        clean.insert(0, "activityId", aid)

        with self._cursor() as cur:
            cur.register("_tmp_act_ds", clean)
            try:
                if not self.table_exists(delta_tbl):
                    cur.execute(f'CREATE TABLE "{delta_tbl}" AS SELECT * FROM _tmp_act_ds')
                else:
                    cur.execute(f'DELETE FROM "{delta_tbl}" WHERE activityId = ?', [aid])
                    # Add any new columns dynamically
                    existing_cols = {
                        r[0]
                        for r in cur.execute(
                            "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
                            [delta_tbl],
                        ).fetchall()
                    }
                    for col in clean.columns:
                        if col not in existing_cols:
                            cur.execute(f'ALTER TABLE "{delta_tbl}" ADD COLUMN "{col}" VARCHAR')
                    cols_sql = ", ".join(f'"{c}"' for c in clean.columns)
                    cur.execute(f'INSERT INTO "{delta_tbl}" ({cols_sql}) SELECT {cols_sql} FROM _tmp_act_ds')
            finally:
                cur.unregister("_tmp_act_ds")
            self._invalidate_schema_cache()
            self.bump_version(dataset)

    def activity_dataset_exists(self, dataset: str, activity_id: str) -> bool:
        aid = str(activity_id)
        delta_tbl = self._delta_table_name(dataset)
        with self._cursor() as cur:
            if self.table_exists(delta_tbl):
                cnt = cur.execute(f'SELECT count(*) FROM "{delta_tbl}" WHERE activityId = ?', [aid]).fetchone()
                if cnt and cnt[0] > 0:
                    return True
            pq_file = self.parquet_path(dataset)
            if pq_file.exists():
                cnt = cur.execute(
                    "SELECT count(*) FROM read_parquet(?) WHERE activityId = ?",
                    [str(pq_file), aid],
                ).fetchone()
                if cnt and cnt[0] > 0:
                    return True
        return (self.base_dir / dataset / f"{aid}.csv").exists()

    def compact_dataset_to_parquet(self, dataset: str) -> Optional[Path]:
        """Merge DuckDB delta table into the sorted ZSTD Parquet file atomically."""
        delta_tbl = self._delta_table_name(dataset)
        pq_file = self.parquet_path(dataset)
        tmp_pq = self.parquet_dir / f".{dataset}.tmp.parquet"

        with self._cursor() as cur:
            has_delta = self.table_exists(delta_tbl)
            has_pq = pq_file.exists()
            if not has_delta:
                return pq_file if has_pq else None

            if has_pq:
                cur.execute(
                    f"""
                    COPY (
                        SELECT * FROM (
                            SELECT * FROM read_parquet(?)
                            WHERE activityId NOT IN (SELECT DISTINCT activityId FROM "{delta_tbl}")
                            UNION ALL BY NAME
                            SELECT * FROM "{delta_tbl}"
                        )
                        ORDER BY activityId
                    ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 16384)
                    """,
                    [str(pq_file), str(tmp_pq)],
                )
            else:
                cur.execute(
                    f"""
                    COPY (
                        SELECT * FROM "{delta_tbl}" ORDER BY activityId
                    ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 16384)
                    """,
                    [str(tmp_pq)],
                )
            os.replace(tmp_pq, pq_file)
            cur.execute(f'DROP TABLE IF EXISTS "{delta_tbl}"')
            self._invalidate_schema_cache()
            self.bump_version(dataset)
            return pq_file

    def write_activity_dataset_batch(
        self,
        dataset: str,
        combined_df: Any,
        *,
        replace_all: bool = False,
    ) -> Optional[Path]:
        """Atomically write/merge a multi-activity dataset straight into ZSTD Parquet."""
        import pyarrow as pa

        is_arrow = isinstance(combined_df, pa.Table)
        if combined_df is None or (combined_df.num_rows == 0 if is_arrow else combined_df.empty):
            return self.parquet_path(dataset) if self.parquet_path(dataset).exists() else None
        col_names = combined_df.column_names if is_arrow else list(combined_df.columns)
        if "activityId" not in col_names:
            raise ValueError("combined_df must contain an 'activityId' column")

        delta_tbl = self._delta_table_name(dataset)
        pq_file = self.parquet_path(dataset)
        tmp_pq = self.parquet_dir / f".{dataset}.batch.tmp.parquet"

        # Fast-path: direct PyArrow ZSTD-1 write on full replace (3x faster write, ~same size)
        if replace_all or not pq_file.exists():
            import pyarrow as pa
            import pyarrow.parquet as pq

            if isinstance(combined_df, pa.Table):
                table = combined_df
            else:
                df_out = combined_df
                if not pd.api.types.is_string_dtype(df_out["activityId"].dtype):
                    df_out = df_out.copy()
                    df_out["activityId"] = df_out["activityId"].astype(str)
                table = pa.Table.from_pandas(df_out, preserve_index=False)
            pq.write_table(table, tmp_pq, compression="zstd", compression_level=1, row_group_size=16384)
            os.replace(tmp_pq, pq_file)
            with self._cursor() as cur:
                if self.table_exists(delta_tbl):
                    cur.execute(f'DROP TABLE IF EXISTS "{delta_tbl}"')
                self._invalidate_schema_cache()
                self.bump_version(dataset)
            return pq_file

        clean = self._prepare_df_for_duckdb(combined_df)
        clean["activityId"] = clean["activityId"].astype(str)

        with self._cursor() as cur:
            cur.register("_tmp_batch_ds", clean)
            try:
                cur.execute(
                    """
                    COPY (
                        SELECT * FROM (
                            SELECT * FROM read_parquet(?)
                            WHERE activityId NOT IN (SELECT DISTINCT activityId FROM _tmp_batch_ds)
                            UNION ALL BY NAME
                            SELECT * FROM _tmp_batch_ds
                        )
                        ORDER BY activityId
                    ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 16384)
                    """,
                    [str(pq_file), str(tmp_pq)],
                )
            finally:
                cur.unregister("_tmp_batch_ds")

            os.replace(tmp_pq, pq_file)
            if self.table_exists(delta_tbl):
                cur.execute(f'DROP TABLE IF EXISTS "{delta_tbl}"')
            self._invalidate_schema_cache()
            self.bump_version(dataset)
            return pq_file

    # ------------------------------------------------------------------
    # Idempotent CSV -> DuckDB + Parquet ZSTD migration (read-only on CSV)
    # ------------------------------------------------------------------
    def migrate_from_csv(
        self,
        source_dir: Optional[Path] = None,
        *,
        force: bool = False,
        include_parquet_datasets: bool = True,
    ) -> Dict[str, Any]:
        """Migrate legacy CSV files into DuckDB + Parquet ZSTD without altering CSVs."""
        src = Path(source_dir) if source_dir is not None else self.base_dir
        if not force and self.data_version("_csv_migrated") > 0:
            return {"skipped": True, "tables": 0, "datasets": 0}

        migrated_tables = 0
        migrated_datasets = 0

        for csv_name, table_name in TABLE_FILE_MAP.items():
            csv_path = src / csv_name
            if not csv_path.exists() or csv_path.stat().st_size == 0:
                continue
            try:
                df = pd.read_csv(csv_path)
            except pd.errors.EmptyDataError:
                continue
            if table_name == "activities" and "startTime" in df.columns:
                from core.time import parse_timestamps_series

                df["startTimeUtc"] = parse_timestamps_series(df["startTime"])
            self.write_table(table_name, df)
            migrated_tables += 1

        if include_parquet_datasets:
            for folder, dataset in PARQUET_DATASETS.items():
                ds_dir = src / folder
                if not ds_dir.is_dir():
                    continue
                csv_files = list(ds_dir.glob("*.csv"))
                if not csv_files:
                    continue
                pq_out = self.parquet_path(dataset)
                tmp_pq = self.parquet_dir / f".{dataset}.mig.parquet"
                glob_pattern = str(ds_dir / "*.csv")
                with self._cursor() as cur:
                    order_col = "activityId, timestamp" if dataset == "timeseries" else "activityId"
                    try:
                        cur.execute(
                            f"""
                            COPY (
                                SELECT
                                    regexp_extract(filename, '([^/\\\\]+)\\.csv$', 1) AS activityId,
                                    * EXCLUDE (filename)
                                FROM read_csv_auto(
                                    ?,
                                    filename=true,
                                    union_by_name=true,
                                    ignore_errors=true,
                                    sample_size=-1
                                )
                                ORDER BY {order_col}
                            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 16384)
                            """,
                            [glob_pattern, str(tmp_pq)],
                        )
                    except Exception:
                        # Fallback without timestamp ordering if schema lacks timestamp
                        cur.execute(
                            """
                            COPY (
                                SELECT
                                    regexp_extract(filename, '([^/\\\\]+)\\.csv$', 1) AS activityId,
                                    * EXCLUDE (filename)
                                FROM read_csv_auto(
                                    ?,
                                    filename=true,
                                    union_by_name=true,
                                    ignore_errors=true,
                                    sample_size=-1
                                )
                                ORDER BY activityId
                            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 16384)
                            """,
                            [glob_pattern, str(tmp_pq)],
                        )
                    os.replace(tmp_pq, pq_out)
                migrated_datasets += 1

        self.bump_version("_csv_migrated")
        return {
            "skipped": False,
            "tables": migrated_tables,
            "datasets": migrated_datasets,
        }

    # ------------------------------------------------------------------
    # Portable dot-decimal CSV export (never exports tokens/secrets)
    # ------------------------------------------------------------------
    def export_to_csv(
        self,
        output_dir: Path,
        *,
        include_timeseries: bool = False,
    ) -> Dict[str, int]:
        """Export relational tables (and optionally timeseries) to portable '.' CSVs."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        tables_exported = 0
        ts_exported = 0

        for csv_name, table_name in TABLE_FILE_MAP.items():
            if table_name in SECRET_TABLES:
                continue
            if not self.table_exists(table_name):
                continue
            df = self.read_table(table_name)
            if "startTimeUtc" in df.columns and table_name == "activities":
                df = df.drop(columns=["startTimeUtc"])
            df.to_csv(out / csv_name, index=False)
            tables_exported += 1

        if include_timeseries:
            pq_ts = self.parquet_path("timeseries")
            if pq_ts.exists():
                ts_dir = out / "timeseries"
                ts_dir.mkdir(parents=True, exist_ok=True)
                all_ids = self.query_df("SELECT DISTINCT activityId FROM read_parquet(?)", [str(pq_ts)])[
                    "activityId"
                ].tolist()
                for aid in all_ids:
                    ts_df = self.read_activity_dataset("timeseries", str(aid))
                    if not ts_df.empty:
                        ts_df.to_csv(ts_dir / f"{aid}.csv", index=False)
                        ts_exported += 1

        return {"tables_exported": tables_exported, "timeseries_exported": ts_exported}

    # ------------------------------------------------------------------
    # CsvStorage-compatible shim so all repos/services work seamlessly
    # ------------------------------------------------------------------
    def _resolve_target(self, relative: str | Path) -> tuple[str, Optional[str], Optional[str]]:
        norm = _normalize_relative(relative)
        if norm in TABLE_FILE_MAP:
            return ("table", TABLE_FILE_MAP[norm], None)
        parts = norm.split("/")
        if len(parts) == 2 and parts[0] in PARQUET_DATASETS and parts[1].endswith(".csv"):
            return ("dataset", PARQUET_DATASETS[parts[0]], parts[1][:-4])
        # Generic CSV table (e.g. race_pacing/<id>.csv or custom test CSVs)
        safe_tbl = f"csv_{_safe_sql_ident(norm[:-4] if norm.endswith('.csv') else norm)}"
        return ("table", safe_tbl, None)

    def read_csv(self, relative: str | Path) -> pd.DataFrame:
        kind, name, aid = self._resolve_target(relative)
        if kind == "dataset" and name and aid:
            return self.read_activity_dataset(name, aid)
        assert name is not None
        df = self.read_table(name)
        if not df.empty:
            return df
        # Lazy fallback for unmigrated standalone CSV
        disk_path = self.base_dir / relative
        if disk_path.exists() and disk_path.stat().st_size > 0:
            try:
                return pd.read_csv(disk_path)
            except pd.errors.EmptyDataError:
                return pd.DataFrame()
        return pd.DataFrame()

    def write_csv(self, relative: str | Path, df: pd.DataFrame) -> None:
        kind, name, aid = self._resolve_target(relative)
        if kind == "dataset" and name and aid:
            self.write_activity_dataset(name, aid, df)
            return
        assert name is not None
        self.write_table(name, df)

    def append_row(self, relative: str | Path, row: Dict[str, Any], columns: Iterable[str]) -> None:
        df = self.read_csv(relative)
        cols = list(columns)
        if df.empty:
            self.write_csv(relative, pd.DataFrame([row], columns=cols))
            return
        combined = df.copy()
        for col in cols:
            if col not in combined.columns:
                combined[col] = pd.Series([None] * len(combined), index=combined.index, dtype="object")
        idx = len(combined)
        for col in combined.columns:
            val = row.get(col, None)
            if isinstance(val, str) and not (
                pd.api.types.is_object_dtype(combined[col].dtype)
                or pd.api.types.is_string_dtype(combined[col].dtype)
            ):
                combined[col] = combined[col].astype("object")
            combined.at[idx, col] = val
        self.write_csv(relative, combined)

    def upsert(self, relative: str | Path, key_cols: List[str], row: Dict[str, Any]) -> None:
        kind, name, aid = self._resolve_target(relative)
        if kind == "dataset" and name and aid:
            df = self.read_activity_dataset(name, aid)
            self.write_activity_dataset(name, aid, pd.concat([df, pd.DataFrame([row])], ignore_index=True))
            return
        assert name is not None
        row_copy = dict(row)
        if name == "activities" and "startTime" in row_copy:
            from core.time import parse_timestamp

            row_copy["startTimeUtc"] = parse_timestamp(row_copy["startTime"])
        self.upsert_table(name, key_cols, row_copy)

    # Convenience helper for Parquet storage stats
    def storage_stats(self) -> Dict[str, Any]:
        db_mb = self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0.0
        pq_files = list(self.parquet_dir.glob("*.parquet"))
        pq_mb = sum(p.stat().st_size for p in pq_files) / (1024 * 1024)
        return {
            "duckdb_mb": round(db_mb, 2),
            "parquet_mb": round(pq_mb, 2),
            "parquet_datasets": [p.stem for p in sorted(pq_files)],
            "total_mb": round(db_mb + pq_mb, 2),
        }
