"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

High-throughput single-pass, multi-core cache rebuild & metrics pipeline
for DuckDB + Parquet ZSTD storage.

Architecture:
1. Batch-read all timeseries in ONE DuckDB Parquet scan (CSV fallback).
2. LPT-scheduled single-pass per-activity compute over a preloaded forkserver
   ProcessPool (compact NumPy IPC, single-threaded BLAS/OMP per worker).
3. Recompute activities_metrics, daily_metrics, weekly_metrics once.
4. O(N) sliding 90-day 0.1-bpm HR histogram sweep + parallel 1D weighted EM.
5. Atomic batch ZSTD Parquet writes via DuckDB COPY.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import multiprocessing
import os
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.storage.duckdb_store import DuckDBStore
from services.hr_zones_service import (
    _HIST_BINS,
    _HIST_CENTERS,
    HR_SMOOTHING_WINDOW,
    HrZonesService,
    _fit_1d_gmm_weighted,
    _hr_to_hist,
)
from services.speed_profile.persistence import compute_activity_bundle
from services.timeseries_service import TimeseriesService
from utils.config import Config
from utils.constants import PROFILE_WINDOW_SIZES


def _init_worker_single_thread() -> None:
    """Prevent BLAS/OpenMP thread oversubscription across ProcessPool workers."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass


def _df_to_col_dict(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Serialize a DataFrame as a lightweight dict of NumPy arrays for fast IPC."""
    return {col: df[col].to_numpy() for col in df.columns}


def _col_dict_to_df(cols: Dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(cols, copy=False)


def _concat_col_dicts(
    items: List[Tuple[str, Dict[str, np.ndarray]]],
) -> pd.DataFrame:
    """Fast single-allocation concatenation of tagged column-array dicts into one DataFrame."""
    if not items:
        return pd.DataFrame()
    all_cols: List[str] = []
    seen: set[str] = set()
    for _, d in items:
        for c in d:
            if c not in seen:
                seen.add(c)
                all_cols.append(c)

    aid_chunks: List[np.ndarray] = []
    col_chunks: Dict[str, List[np.ndarray]] = {c: [] for c in all_cols}
    for aid, d in items:
        n = len(next(iter(d.values())))
        aid_chunks.append(np.full(n, aid, dtype=object))
        for c in all_cols:
            arr = d.get(c)
            if arr is None:
                col_chunks[c].append(np.full(n, np.nan, dtype=np.float64))
            else:
                col_chunks[c].append(arr)

    out: Dict[str, np.ndarray] = {"activityId": np.concatenate(aid_chunks)}
    for c in all_cols:
        out[c] = np.concatenate(col_chunks[c])
    return pd.DataFrame(out, copy=False)


def _prepare_hr_zone_arrays(
    ts_df: pd.DataFrame,
    metrics_ts_df: Optional[pd.DataFrame],
) -> Optional[Dict[str, np.ndarray]]:
    """Extract compact float64 arrays for fast in-memory HR zone summary & histogram."""
    if ts_df.empty or "hr" not in ts_df.columns or "timestamp" not in ts_df.columns:
        return None
    ts_parsed = pd.to_datetime(ts_df["timestamp"], errors="coerce")
    valid_t = ts_parsed.notna()
    if not valid_t.any():
        return None

    hr_raw = pd.to_numeric(ts_df["hr"], errors="coerce")
    if hr_raw[valid_t].dropna().empty:
        return None

    tz_aware = getattr(ts_parsed.dt, "tz", None) is not None
    ns_dtype = "datetime64[ns, UTC]" if tz_aware else "datetime64[ns]"
    t_vals = ts_parsed[valid_t].astype(ns_dtype).astype(np.int64).to_numpy()
    order = np.argsort(t_vals)
    t_ns = t_vals[order]
    hr_sorted = hr_raw[valid_t].to_numpy(dtype=np.float64)[order]

    hr_smooth = (
        pd.Series(hr_sorted)
        .rolling(window=HR_SMOOTHING_WINDOW, min_periods=1, center=True)
        .mean()
        .to_numpy(dtype=np.float64)
    )
    diffs = np.clip(np.diff(t_ns).astype(np.float64) / 1e9, 0.0, None)
    pos = diffs[diffs > 0.0]
    default_step = float(np.median(pos)) if pos.size > 0 else 1.0
    durations = np.empty(t_ns.size, dtype=np.float64)
    durations[0] = default_step
    if t_ns.size > 1:
        durations[1:] = diffs

    speed_kmh = (
        pd.to_numeric(ts_df["paceKmh"], errors="coerce").to_numpy(dtype=np.float64)[valid_t.to_numpy()][order]
        if "paceKmh" in ts_df.columns
        else np.full(t_ns.size, np.nan, dtype=np.float64)
    )
    speedeq = speed_kmh.copy()
    if metrics_ts_df is not None and not metrics_ts_df.empty and "speedeq_smooth" in metrics_ts_df.columns:
        seq = pd.to_numeric(metrics_ts_df["speedeq_smooth"], errors="coerce").to_numpy(dtype=np.float64)
        m = min(speedeq.size, seq.size)
        if m > 0:
            speedeq[:m] = np.where(np.isfinite(seq[:m]), seq[:m], speedeq[:m])

    keep = np.isfinite(hr_smooth)
    if not keep.any():
        return None
    hr_smooth_clean = hr_smooth[keep]
    ref_hr = hr_smooth_clean
    if metrics_ts_df is not None and not metrics_ts_df.empty and "hr_smooth" in metrics_ts_df.columns:
        m_hr = pd.to_numeric(metrics_ts_df["hr_smooth"], errors="coerce").to_numpy(dtype=np.float64)
        m_hr = m_hr[np.isfinite(m_hr)]
        if m_hr.size > 0:
            ref_hr = m_hr

    return {
        "hr_smooth": hr_smooth_clean,
        "durations": durations[keep],
        "speed_kmh": speed_kmh[keep],
        "speedeq": speedeq[keep],
        "ref_hist": _hr_to_hist(ref_hr),
    }


# Fork Copy-On-Write shared read-only map: eliminates ~150 MB input pickling over IPC!
_FORK_TS_MAP: Dict[str, Dict[str, np.ndarray]] = {}
_FORK_HR_ARRAYS: Dict[str, Dict[str, np.ndarray]] = {}


def _compute_descent_m_fast(ts_cols: Dict[str, np.ndarray]) -> float:
    """Fast NumPy descent (m) matching MetricsComputationService._activity_descent_m."""
    raw = ts_cols.get("elevationM")
    if raw is None or len(raw) < 2:
        return 0.0
    elev = pd.to_numeric(pd.Series(raw), errors="coerce").ffill().to_numpy(dtype=np.float64)
    diffs = np.diff(elev)
    neg = diffs[diffs < 0.0]
    return float(-neg.sum()) if neg.size > 0 else 0.0


def _worker_process_chunk_cow(
    args: Tuple[int, List[str], int, List[int], str],
) -> Dict[str, Any]:
    """Zero-IPC-payload fork worker: reads from COW memory & writes ZSTD Parquet shards locally."""
    import pyarrow.parquet as pq

    chunk_idx, aids, n_clusters, window_sizes, shard_dir = args
    mts_items: List[Tuple[str, Dict[str, np.ndarray]]] = []
    sp_items: List[Tuple[str, Dict[str, np.ndarray]]] = []
    meta_rows: List[Dict[str, Any]] = []

    for aid in aids:
        ts_cols = _FORK_TS_MAP.get(aid)
        if ts_cols is None:
            continue
        ts_df = _col_dict_to_df(ts_cols)
        bundle = compute_activity_bundle(ts_df, n_clusters=n_clusters, window_sizes=window_sizes)
        mts_df = bundle.get("metrics_ts_df")
        sp_df = bundle.get("speed_profile_df")
        if mts_df is not None and not mts_df.empty:
            mts_items.append((aid, _df_to_col_dict(mts_df)))
        if sp_df is not None and not sp_df.empty:
            sp_items.append((aid, _df_to_col_dict(sp_df)))
        hr_arrays = _prepare_hr_zone_arrays(ts_df, mts_df)
        meta_rows.append(
            {
                "activity_id": aid,
                "hr_speed_shift": bundle.get("hr_speed_shift", 0),
                "descent_m": _compute_descent_m_fast(ts_cols),
                "hr_arrays": hr_arrays,
            }
        )

    mts_shard_path: Optional[str] = None
    sp_shard_path: Optional[str] = None
    if mts_items:
        tbl_m = _concat_col_dicts_arrow(mts_items, include_row_seq=True)
        p_m = str(Path(shard_dir) / f"mts_{chunk_idx:03d}.parquet")
        pq.write_table(tbl_m, p_m, compression="zstd", compression_level=1, row_group_size=16384)
        mts_shard_path = p_m
    if sp_items:
        tbl_s = _concat_col_dicts_arrow(sp_items, include_row_seq=True)
        p_s = str(Path(shard_dir) / f"sp_{chunk_idx:03d}.parquet")
        pq.write_table(tbl_s, p_s, compression="zstd", compression_level=1, row_group_size=16384)
        sp_shard_path = p_s

    return {
        "mts_shard": mts_shard_path,
        "sp_shard": sp_shard_path,
        "meta": meta_rows,
    }


def _merge_parquet_shards(
    store: DuckDBStore,
    dataset: str,
    shard_paths: List[str],
    *,
    replace_all: bool,
) -> Optional[Path]:
    """Merge worker-written Parquet shards into the final ZSTD Parquet via DuckDB C++ COPY."""
    if not shard_paths:
        return None
    delta_tbl = store._delta_table_name(dataset)
    pq_file = store.parquet_path(dataset)
    tmp_pq = store.parquet_dir / f".{dataset}.merge.tmp.parquet"

    with store._cursor() as cur:
        if not replace_all and pq_file.exists():
            cur.execute(
                """
                COPY (
                    SELECT * EXCLUDE (_row_seq) FROM (
                        SELECT *, 0 AS _row_seq FROM read_parquet(?)
                        WHERE activityId NOT IN (
                            SELECT DISTINCT activityId FROM read_parquet(?, union_by_name=true)
                        )
                        UNION ALL BY NAME
                        SELECT * FROM read_parquet(?, union_by_name=true)
                    )
                    ORDER BY activityId, _row_seq
                ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 16384)
                """,
                [str(pq_file), shard_paths, shard_paths, str(tmp_pq)],
            )
        else:
            cur.execute(
                """
                COPY (
                    SELECT * EXCLUDE (_row_seq) FROM (
                        SELECT * FROM read_parquet(?, union_by_name=true)
                        ORDER BY activityId, _row_seq
                    )
                ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 16384)
                """,
                [shard_paths, str(tmp_pq)],
            )
        os.replace(tmp_pq, pq_file)
        if store.table_exists(delta_tbl):
            cur.execute(f'DROP TABLE IF EXISTS "{delta_tbl}"')
        store._invalidate_schema_cache()
        store.bump_version(dataset)
    return pq_file


def _worker_process_chunk(
    args: Tuple[List[Tuple[str, Dict[str, np.ndarray]]], int, List[int]],
) -> List[Dict[str, Any]]:
    """ProcessPool worker (spawn/sequential fallback): receives ts arrays directly."""
    items, n_clusters, window_sizes = args
    results: List[Dict[str, Any]] = []
    for aid, ts_cols in items:
        ts_df = _col_dict_to_df(ts_cols)
        bundle = compute_activity_bundle(ts_df, n_clusters=n_clusters, window_sizes=window_sizes)
        mts_df = bundle.get("metrics_ts_df")
        sp_df = bundle.get("speed_profile_df")
        hr_arrays = _prepare_hr_zone_arrays(ts_df, mts_df)
        results.append(
            {
                "activity_id": aid,
                "metrics_ts_cols": _df_to_col_dict(mts_df) if (mts_df is not None and not mts_df.empty) else None,
                "speed_profile_cols": _df_to_col_dict(sp_df) if (sp_df is not None and not sp_df.empty) else None,
                "hr_speed_shift": bundle.get("hr_speed_shift", 0),
                "descent_m": _compute_descent_m_fast(ts_cols),
                "hr_arrays": hr_arrays,
            }
        )
    return results


def _build_zone_summary_numpy(
    hr_smooth: np.ndarray,
    durations: np.ndarray,
    speed_kmh: np.ndarray,
    speedeq: np.ndarray,
    zones: np.ndarray,
    zone_count: int,
    shift_steps: int,
) -> Dict[str, np.ndarray]:
    """Fast vectorized per-activity HR zone summary matching HrZonesService._build_zone_summary."""
    n = hr_smooth.size
    spd = speed_kmh
    seq = speedeq
    if shift_steps != 0 and n > 0:
        spd = np.full(n, np.nan, dtype=np.float64)
        seq = np.full(n, np.nan, dtype=np.float64)
        if shift_steps > 0 and shift_steps < n:
            spd[:-shift_steps] = speed_kmh[shift_steps:]
            seq[:-shift_steps] = speedeq[shift_steps:]
        elif shift_steps < 0 and (-shift_steps) < n:
            k = -shift_steps
            spd[k:] = speed_kmh[:-k]
            seq[k:] = speedeq[:-k]

    total_time = float(durations.sum())
    zone_arr = np.arange(1, zone_count + 1, dtype=np.int64)
    label_arr = np.array([f"Z{z}" for z in range(1, zone_count + 1)], dtype=object)
    hr_mean = np.full(zone_count, np.nan, dtype=np.float64)
    hr_min = np.full(zone_count, np.nan, dtype=np.float64)
    hr_max = np.full(zone_count, np.nan, dtype=np.float64)
    time_sec = np.zeros(zone_count, dtype=np.float64)
    avg_spd = np.full(zone_count, np.nan, dtype=np.float64)
    avg_seq = np.full(zone_count, np.nan, dtype=np.float64)
    pct_time = np.zeros(zone_count, dtype=np.float64)

    for i, z in enumerate(range(1, zone_count + 1)):
        mask = zones == z
        if mask.any():
            h_z = hr_smooth[mask]
            t_z = float(durations[mask].sum())
            s_z = spd[mask]
            s_fin = s_z[np.isfinite(s_z)]
            eq_z = seq[mask]
            eq_fin = eq_z[np.isfinite(eq_z)]
            hr_mean[i] = float(h_z.mean())
            hr_min[i] = float(h_z.min())
            hr_max[i] = float(h_z.max())
            time_sec[i] = t_z
            if s_fin.size > 0:
                avg_spd[i] = float(s_fin.mean())
            if eq_fin.size > 0:
                avg_seq[i] = float(eq_fin.mean())
            if total_time > 0.0:
                pct_time[i] = t_z / total_time * 100.0

    return {
        "zone": zone_arr,
        "zone_label": label_arr,
        "hr_mean": hr_mean,
        "hr_min": hr_min,
        "hr_max": hr_max,
        "time_seconds": time_sec,
        "avg_speed_kmh": avg_spd,
        "avg_speedeq_kmh": avg_seq,
        "pct_time": pct_time,
    }


def _concat_col_dicts_arrow(
    items: List[Tuple[str, Dict[str, np.ndarray]]],
    *,
    include_row_seq: bool = False,
) -> Any:
    """Zero-DataFrame concatenation directly into a PyArrow Table for instant ZSTD Parquet write."""
    import pyarrow as pa

    if not items:
        return None
    all_cols: List[str] = []
    seen: set[str] = set()
    for _, d in items:
        for c in d:
            if c not in seen:
                seen.add(c)
                all_cols.append(c)

    aid_arrays: List[pa.Array] = []
    seq_chunks: List[np.ndarray] = []
    col_chunks: Dict[str, List[np.ndarray]] = {c: [] for c in all_cols}
    for aid, d in items:
        n = len(next(iter(d.values())))
        aid_arrays.append(pa.array(np.repeat(aid, n), type=pa.string()))
        if include_row_seq:
            seq_chunks.append(np.arange(n, dtype=np.int32))
        for c in all_cols:
            arr = d.get(c)
            if arr is None:
                col_chunks[c].append(np.full(n, np.nan, dtype=np.float64))
            else:
                col_chunks[c].append(arr)

    names = ["activityId", *(["_row_seq"] if include_row_seq else []), *all_cols]
    arrays: List[Any] = [pa.chunked_array(aid_arrays)]
    if include_row_seq:
        arrays.append(pa.array(np.concatenate(seq_chunks)))
    for c in all_cols:
        arrays.append(pa.array(np.concatenate(col_chunks[c])))
    return pa.Table.from_arrays(arrays, names=names)


_GmmParams = Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, int]]
_GmmTaskResult = Tuple[int, str, Optional[Dict[str, object]], Optional[_GmmParams]]


def _worker_fit_gmm_only_chunk(
    args: Tuple[List[Tuple[int, str, str, np.ndarray]], int],
) -> List[_GmmTaskResult]:
    """Zero-array-IPC GMM worker: takes only 24 KB histograms, returns tiny fitted params."""
    tasks, zone_count = args
    out: List[_GmmTaskResult] = []
    for row_idx, aid, fit_date_str, fit_hist in tasks:
        nz = np.flatnonzero(fit_hist)
        if nz.size < 2:
            out.append((row_idx, aid, None, None))
            continue
        vals = _HIST_CENTERS[nz]
        weights = fit_hist[nz]
        sample_count = int(weights.sum())
        max_k = min(zone_count, sample_count, int(vals.size))
        if max_k < 2:
            out.append((row_idx, aid, None, None))
            continue

        fitted = None
        for k in range(max_k, 1, -1):
            fitted = _fit_1d_gmm_weighted(vals, weights, k)
            if fitted is not None:
                break
        if fitted is None:
            out.append((row_idx, aid, None, None))
            continue

        gmm, zone_map, sorted_means = fitted
        borders = [
            float((sorted_means[i] + sorted_means[i + 1]) * 0.5)
            for i in range(sorted_means.size - 1)
        ]
        payload: Dict[str, object] = {f"hrZone_z{i}_upper": np.nan for i in range(1, 5)}
        for i, b in enumerate(borders[:4], start=1):
            payload[f"hrZone_z{i}_upper"] = b
        payload["hrZone_gmm_sample_count"] = sample_count
        payload["hrZone_gmm_fit_date"] = fit_date_str
        payload["hrZone_zone_count"] = int(max(2, min(int(sorted_means.size), 5)))
        out.append((row_idx, aid, payload, (gmm.means_, gmm.variances_, gmm.weights_, zone_map)))
    return out


def _load_timeseries_col_map(
    store: DuckDBStore,
    config: Config,
    activity_ids: Sequence[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Load all requested activity timeseries in ~100 ms via PyArrow Parquet + run_end_encode."""
    wanted_set = {str(aid) for aid in activity_ids if str(aid)}
    if not wanted_set:
        return {}
    ts_map: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Check DuckDB delta table first (if recent writes haven't been compacted yet)
    delta_tbl = store._delta_table_name("timeseries")
    if store.table_exists(delta_tbl):
        delta_df = store.read_table(delta_tbl)
        if not delta_df.empty and "activityId" in delta_df.columns:
            for aid, grp in delta_df.groupby("activityId", sort=False):
                aid_s = str(aid)
                if aid_s in wanted_set:
                    ts_map[aid_s] = _df_to_col_dict(grp.drop(columns=["activityId"]).reset_index(drop=True))

    # 2. Ultra-fast zero-sort PyArrow read_parquet + run_end_encode (~100 ms for 1.2M rows!)
    pq_file = store.parquet_path("timeseries")
    remaining = wanted_set - set(ts_map.keys())
    if remaining and pq_file.exists():
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        tbl = pq.read_table(pq_file)
        if tbl.num_rows > 0 and "activityId" in tbl.column_names:
            cols = [c for c in tbl.column_names if c != "activityId"]
            col_np = {c: tbl.column(c).to_numpy(zero_copy_only=False) for c in cols}
            aid_col = tbl.column("activityId").combine_chunks()
            ree = pc.run_end_encode(aid_col)
            run_ends = ree.run_ends.to_numpy()
            run_vals = ree.values.to_pylist()

            # Group runs (single pass; handles both sorted & multi-run Parquet cleanly)
            spans_by_aid: Dict[str, List[Tuple[int, int]]] = {}
            start = 0
            for end, val in zip(run_ends, run_vals):
                end_i = int(end)
                aid_s = str(val)
                if aid_s in remaining:
                    spans_by_aid.setdefault(aid_s, []).append((start, end_i))
                start = end_i

            for aid_s, spans in spans_by_aid.items():
                if len(spans) == 1:
                    s, e = spans[0]
                    ts_map[aid_s] = {c: col_np[c][s:e] for c in cols}
                else:
                    ts_map[aid_s] = {
                        c: np.concatenate([col_np[c][s:e] for s, e in spans]) for c in cols
                    }

    # 3. Fallback for any activity only present as legacy CSV
    ts_dir = config.timeseries_dir
    if ts_dir.exists():
        for aid in wanted_set:
            if aid in ts_map:
                continue
            p = ts_dir / f"{aid}.csv"
            if p.exists():
                try:
                    df = pd.read_csv(p)
                    if not df.empty:
                        ts_map[aid] = _df_to_col_dict(df)
                except Exception:
                    pass
    return ts_map


def _create_pool(workers: int) -> tuple[Optional[concurrent.futures.ProcessPoolExecutor], bool]:
    """Create a fast multi-core ProcessPool. Returns (pool, is_fork_cow)."""
    if workers <= 1:
        return None, False
    methods = multiprocessing.get_all_start_methods()
    start_method = "fork" if "fork" in methods else ("forkserver" if "forkserver" in methods else "spawn")
    try:
        mp_ctx = multiprocessing.get_context(start_method)
        if start_method == "forkserver":
            mp_ctx.set_forkserver_preload(
                ["numpy", "pandas", "sklearn.cluster", "core.metrics.fast_rebuild"]
            )
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp_ctx,
            initializer=_init_worker_single_thread,
        )
        return pool, (start_method == "fork")
    except Exception:
        return None, False


def rebuild_cache_parallel(
    store: DuckDBStore,
    config: Config,
    *,
    athlete_id: Optional[str] = None,
    activity_ids: Optional[Sequence[str]] = None,
    max_workers: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Single-pass multi-core cache & metrics recomputation over DuckDB + Parquet ZSTD."""
    from services.metrics_service import MetricsComputationService

    timings: Dict[str, float] = {}
    t_total_start = time.perf_counter()

    msvc = MetricsComputationService(store, config=config)
    activities_df = msvc.activities.list(athleteId=athlete_id) if athlete_id else msvc.activities.list()
    if activities_df.empty or "activityId" not in activities_df.columns:
        return {"activities": 0, "timings_ms": timings}

    if activity_ids is not None:
        id_set = {str(a) for a in activity_ids}
        target_df = activities_df[activities_df["activityId"].astype(str).isin(id_set)].copy()
    else:
        target_df = activities_df.copy()

    target_ids = target_df["activityId"].astype(str).dropna().unique().tolist()
    if not target_ids:
        return {"activities": 0, "timings_ms": timings}

    # 1. Batch-load all timeseries in ONE DuckDB Parquet scan (O(N) contiguous slicing)
    t0 = time.perf_counter()
    ts_map = _load_timeseries_col_map(store, config, target_ids)
    timings["load_timeseries_ms"] = (time.perf_counter() - t0) * 1000.0

    # 2. LPT-scheduled single-pass per-activity compute across CPU cores
    t0 = time.perf_counter()
    items: List[Tuple[str, Dict[str, np.ndarray]]] = [(aid, ts_map[aid]) for aid in target_ids if aid in ts_map]
    items.sort(key=lambda kv: len(next(iter(kv[1].values()))), reverse=True)

    n_cpus = os.cpu_count() or 4
    workers = max_workers or min(n_cpus, 24, max(1, len(items) // 4))

    # Populate fork COW global BEFORE creating the fork pool -> zero input pickling!
    global _FORK_TS_MAP
    _FORK_TS_MAP = ts_map
    pool, is_fork_cow = _create_pool(workers) if len(items) >= 8 else (None, False)

    mts_items: List[Tuple[str, Dict[str, np.ndarray]]] = []
    sp_items: List[Tuple[str, Dict[str, np.ndarray]]] = []
    mts_shards: List[str] = []
    sp_shards: List[str] = []
    hr_arrays_by_id: Dict[str, Dict[str, np.ndarray]] = {}
    hr_shift_by_id: Dict[str, int] = {}
    descent_by_id: Dict[str, float] = {}
    shard_tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None

    try:
        if items:
            done = 0
            total_items = len(items)
            if pool is None:
                processed_chunks = [_worker_process_chunk((items, config.n_cluster, PROFILE_WINDOW_SIZES))]
                for chunk_res in processed_chunks:
                    for item in chunk_res:
                        aid = item["activity_id"]
                        done += 1
                        if progress_callback:
                            progress_callback(done, total_items, aid)
                        if item["metrics_ts_cols"] is not None:
                            mts_items.append((aid, item["metrics_ts_cols"]))
                        if item["speed_profile_cols"] is not None:
                            sp_items.append((aid, item["speed_profile_cols"]))
                        hr_shift_by_id[aid] = int(item["hr_speed_shift"] or 0)
                        descent_by_id[aid] = float(item.get("descent_m") or 0.0)
                        if item["hr_arrays"] is not None:
                            hr_arrays_by_id[aid] = item["hr_arrays"]
            elif is_fork_cow:
                shard_tmpdir = tempfile.TemporaryDirectory(prefix="rm_shards_")
                aids_sorted = [aid for aid, _ in items]
                n_chunks = min(len(aids_sorted), workers * 2)
                cow_chunks = [
                    (i, aids_sorted[i::n_chunks], config.n_cluster, PROFILE_WINDOW_SIZES, shard_tmpdir.name)
                    for i in range(n_chunks)
                ]
                for res_shard in pool.map(_worker_process_chunk_cow, cow_chunks):
                    if res_shard["mts_shard"]:
                        mts_shards.append(res_shard["mts_shard"])
                    if res_shard["sp_shard"]:
                        sp_shards.append(res_shard["sp_shard"])
                    for item in res_shard["meta"]:
                        aid = item["activity_id"]
                        done += 1
                        if progress_callback:
                            progress_callback(done, total_items, aid)
                        hr_shift_by_id[aid] = int(item["hr_speed_shift"] or 0)
                        descent_by_id[aid] = float(item.get("descent_m") or 0.0)
                        if item["hr_arrays"] is not None:
                            hr_arrays_by_id[aid] = item["hr_arrays"]
            else:
                n_chunks = min(len(items), workers * 2)
                chunks = [
                    (items[i::n_chunks], config.n_cluster, PROFILE_WINDOW_SIZES)
                    for i in range(n_chunks)
                ]
                for chunk_res in pool.map(_worker_process_chunk, chunks):
                    for item in chunk_res:
                        aid = item["activity_id"]
                        done += 1
                        if progress_callback:
                            progress_callback(done, total_items, aid)
                        if item["metrics_ts_cols"] is not None:
                            mts_items.append((aid, item["metrics_ts_cols"]))
                        if item["speed_profile_cols"] is not None:
                            sp_items.append((aid, item["speed_profile_cols"]))
                        hr_shift_by_id[aid] = int(item["hr_speed_shift"] or 0)
                        descent_by_id[aid] = float(item.get("descent_m") or 0.0)
                        if item["hr_arrays"] is not None:
                            hr_arrays_by_id[aid] = item["hr_arrays"]

        timings["parallel_single_pass_ms"] = (time.perf_counter() - t0) * 1000.0

        # 3. Atomic merge of worker Parquet shards (C++ DuckDB) or direct PyArrow write
        t0 = time.perf_counter()
        replace_full = activity_ids is None and athlete_id is None
        if mts_shards:
            _merge_parquet_shards(store, "metrics_ts", mts_shards, replace_all=replace_full)
        elif mts_items:
            payload_mts = _concat_col_dicts_arrow(mts_items) if replace_full else _concat_col_dicts(mts_items)
            store.write_activity_dataset_batch("metrics_ts", payload_mts, replace_all=replace_full)
        if sp_shards:
            _merge_parquet_shards(store, "speed_profil", sp_shards, replace_all=replace_full)
        elif sp_items:
            payload_sp = _concat_col_dicts_arrow(sp_items) if replace_full else _concat_col_dicts(sp_items)
            store.write_activity_dataset_batch("speed_profil", payload_sp, replace_all=replace_full)
        timings["write_metrics_speed_parquet_ms"] = (time.perf_counter() - t0) * 1000.0

        # 4. Core activity metrics (DistEq, TRIMP, category) + daily/weekly aggregates
        t0 = time.perf_counter()
        msvc._precomputed_hr_shift = hr_shift_by_id
        msvc._precomputed_descent_m = descent_by_id
        target_athletes = sorted(target_df["athleteId"].dropna().astype(str).unique().tolist())
        hr_profiles = msvc._load_hr_profiles()
        existing_all_metrics = msvc.activity_metrics.list()

        if activity_ids is None:
            act_frames: List[pd.DataFrame] = []
            plan_frames: List[pd.DataFrame] = []
            wk_frames: List[pd.DataFrame] = []
            day_frames: List[pd.DataFrame] = []
            for ath in target_athletes:
                ath_acts = msvc.activities.list(athleteId=ath)
                ath_plan = msvc.sessions.list(athleteId=ath)
                am = msvc._compute_activity_metrics(
                    athlete_id=ath, activities_df=ath_acts, hr_profile=hr_profiles.get(ath)
                )
                if not am.empty and "activityId" in am.columns and hr_shift_by_id:
                    am["hrSpeedShift"] = am["activityId"].astype(str).map(
                        lambda a: hr_shift_by_id.get(a, 0)
                    )
                pm = msvc._compute_planned_metrics(
                    athlete_id=ath, planned_df=ath_plan, hr_profile=hr_profiles.get(ath)
                )
                act_frames.append(am)
                plan_frames.append(pm)
                wk_frames.append(
                    msvc._build_weekly_metrics(athlete_id=ath, actual_metrics_df=am, planned_metrics_df=pm)
                )
                day_frames.append(msvc._build_daily_metrics(athlete_id=ath, actual_metrics_df=am))

            msvc._persist_frame(msvc.activity_metrics, act_frames, set(target_athletes), replace_all=replace_full)
            msvc._persist_frame(msvc.planned_metrics, plan_frames, set(target_athletes), replace_all=replace_full)
            msvc._persist_frame(msvc.weekly_repo, wk_frames, set(target_athletes), replace_all=replace_full)
            msvc._persist_frame(msvc.daily_repo, day_frames, set(target_athletes), replace_all=replace_full)
        else:
            id_set = set(target_ids)
            for ath in target_athletes:
                ath_sub = target_df[target_df["athleteId"].astype(str) == ath]
                am = msvc._compute_activity_metrics(
                    athlete_id=ath, activities_df=ath_sub, hr_profile=hr_profiles.get(ath)
                )
                if not am.empty and hr_shift_by_id:
                    am["hrSpeedShift"] = am["activityId"].astype(str).map(lambda a: hr_shift_by_id.get(a, 0))
                if not am.empty:
                    if existing_all_metrics.empty:
                        merged = am
                    else:
                        kept = existing_all_metrics[~existing_all_metrics["activityId"].astype(str).isin(id_set)]
                        merged = pd.concat([kept, am], ignore_index=True)
                    merged = merged[msvc.activity_metrics.headers]
                    store.write_csv(msvc.activity_metrics.file_name, merged)
                    existing_all_metrics = merged
                actual_m = msvc.activity_metrics.list(athleteId=ath)
                planned_m = msvc.planned_metrics.list(athleteId=ath)
                start_d = msvc._resolve_impacted_start_date(ath_sub, am)
                if start_d is None:
                    wk = msvc._build_weekly_metrics(
                        athlete_id=ath, actual_metrics_df=actual_m, planned_metrics_df=planned_m
                    )
                    dy = msvc._build_daily_metrics(athlete_id=ath, actual_metrics_df=actual_m)
                else:
                    wk = msvc._build_weekly_metrics_from_date(
                        athlete_id=ath, actual_metrics_df=actual_m, planned_metrics_df=planned_m, start_date=start_d
                    )
                    dy = msvc._build_daily_metrics_from_date(
                        athlete_id=ath, actual_metrics_df=actual_m, start_date=start_d
                    )
                msvc._persist_frame(msvc.weekly_repo, [wk], {ath}, replace_all=False)
                msvc._persist_frame(msvc.daily_repo, [dy], {ath}, replace_all=False)
        timings["core_and_aggregates_ms"] = (time.perf_counter() - t0) * 1000.0

        # 5. O(N) sliding 90-day HR histogram sweep + zero-array-IPC parallel 1D weighted EM
        t0 = time.perf_counter()
        zone_count, window_days = msvc._zone_params()
        hr_svc = HrZonesService(
            storage=store,
            ts_service=TimeseriesService(config, storage=store),
            zone_count=zone_count,
            window_days=window_days,
        )
        metrics_full = hr_svc._ensure_border_columns(store.read_csv("activities_metrics.csv"))
        allowed_types = set(hr_svc.fit_activity_types)
        gmm_tasks: List[Tuple[int, str, str, np.ndarray]] = []

        for ath in target_athletes:
            ath_mask = metrics_full["athleteId"].astype(str) == ath
            sub = metrics_full.loc[ath_mask].copy()
            if sub.empty:
                continue
            sub["_sort_date"] = pd.to_datetime(sub.get("startDate"), errors="coerce")
            sub = sub.sort_values(["_sort_date", "activityId"])

            win_deque: deque[tuple[dt.date, str]] = deque()
            win_hist = np.zeros(_HIST_BINS, dtype=np.int64)
            in_win: set[str] = set()

            for row_idx, row in sub.iterrows():
                aid = str(row.get("activityId") or "").strip()
                if not aid:
                    continue
                act_dt = row["_sort_date"]
                act_date = act_dt.date() if pd.notna(act_dt) else None
                cat = str(row.get("category") or "").strip().upper()
                eligible = (not allowed_types) or (cat in allowed_types)
                arrs = hr_arrays_by_id.get(aid)

                if act_date is not None:
                    cutoff = act_date - dt.timedelta(days=window_days)
                    while win_deque and win_deque[0][0] < cutoff:
                        _, old_aid = win_deque.popleft()
                        in_win.discard(old_aid)
                        old_arrs = hr_arrays_by_id.get(old_aid)
                        if old_arrs is not None:
                            win_hist -= old_arrs["ref_hist"]
                    if eligible and aid not in in_win and arrs is not None:
                        win_deque.append((act_date, aid))
                        in_win.add(aid)
                        win_hist += arrs["ref_hist"]

                if arrs is None:
                    continue
                if activity_ids is not None and aid not in set(target_ids):
                    continue

                act_hist = arrs["ref_hist"]
                if act_date is not None and int(win_hist.sum()) >= 6:
                    fit_hist = win_hist.copy() if aid in in_win else (win_hist + act_hist)
                else:
                    fit_hist = act_hist.copy()
                gmm_tasks.append((int(row_idx), aid, str(act_date or dt.date.today()), fit_hist))

        zone_items: List[Tuple[str, Dict[str, np.ndarray]]] = []
        if gmm_tasks:
            if pool is None or len(gmm_tasks) < 16:
                gmm_chunks = [_worker_fit_gmm_only_chunk((gmm_tasks, zone_count))]
            else:
                n_g = min(len(gmm_tasks), workers * 2)
                task_chunks = [(gmm_tasks[i::n_g], zone_count) for i in range(n_g)]
                gmm_chunks = list(pool.map(_worker_fit_gmm_only_chunk, task_chunks))

            from services.hr_zones_service import _Weighted1DGMM

            for chunk_out in gmm_chunks:
                for row_idx, aid, payload, params in chunk_out:
                    if payload is not None:
                        for k, v in payload.items():
                            metrics_full.at[row_idx, k] = v
                    if params is not None and aid in hr_arrays_by_id:
                        means_, vars_, weights_, zone_map = params
                        arrs = hr_arrays_by_id[aid]
                        gmm_local = _Weighted1DGMM(means_=means_, variances_=vars_, weights_=weights_)
                        comps = gmm_local.predict(arrs["hr_smooth"])
                        zones = np.array([zone_map[int(c)] for c in comps], dtype=np.int64)
                        summary_cols = _build_zone_summary_numpy(
                            arrs["hr_smooth"],
                            arrs["durations"],
                            arrs["speed_kmh"],
                            arrs["speedeq"],
                            zones,
                            zone_count,
                            int(hr_shift_by_id.get(aid, 0)),
                        )
                        zone_items.append((aid, summary_cols))

        metrics_full, _ = hr_svc._harmonize_zone_payloads(metrics_full, athlete_id=athlete_id)
        store.write_csv("activities_metrics.csv", metrics_full)
        if zone_items:
            payload_z = (
                _concat_col_dicts_arrow(zone_items) if replace_full else _concat_col_dicts(zone_items)
            )
            store.write_activity_dataset_batch("hr_zones", payload_z, replace_all=replace_full)
        timings["hr_zones_parallel_ms"] = (time.perf_counter() - t0) * 1000.0
    finally:
        _FORK_TS_MAP = {}
        if shard_tmpdir is not None:
            shard_tmpdir.cleanup()
        if pool is not None:
            pool.shutdown(wait=True)

    timings["total_ms"] = (time.perf_counter() - t_total_start) * 1000.0
    return {
        "activities": len(target_ids),
        "with_timeseries": len(items),
        "hr_zones_computed": len(zone_items),
        "timings_ms": timings,
    }
