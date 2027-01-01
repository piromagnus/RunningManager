"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Geospatial route fingerprints: polyline decoding, equidistant track resampling,
route-shape classification, compact base64 point encoding, direction-aware
Chamfer/corridor comparison, geo-match classification, and Union-Find route
clustering. Pure numpy math — no geospatial heavy dependencies.
"""

from __future__ import annotations

import base64
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from core.sports import normalize_sport_type

FINGERPRINT_POINTS = 40
EARTH_RADIUS_M = 6_371_000.0
MIN_TRACK_LENGTH_M = 100.0
LOOP_CLOSE_M = 150.0
CORRIDOR_DEFAULT_M = 30.0


def decode_google_polyline(encoded: str) -> np.ndarray:
    """Decode a Google-encoded polyline (precision 5) into an Nx2 float64 (lat, lon) array."""
    if not encoded:
        return np.empty((0, 2), dtype=np.float64)
    text = str(encoded)
    coords: list[tuple[float, float]] = []
    index = 0
    lat = 0
    lon = 0
    n = len(text)
    while index < n:
        result = 0
        shift = 0
        while index < n:
            b = ord(text[index]) - 63
            index += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        lat += ~(result >> 1) if (result & 1) else (result >> 1)
        result = 0
        shift = 0
        while index < n:
            b = ord(text[index]) - 63
            index += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        lon += ~(result >> 1) if (result & 1) else (result >> 1)
        coords.append((lat / 1e5, lon / 1e5))
    return np.asarray(coords, dtype=np.float64)


def haversine_m(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    """Vectorized Haversine distance in meters between coordinate arrays."""
    p1 = np.radians(np.asarray(lat1, dtype=np.float64))
    p2 = np.radians(np.asarray(lat2, dtype=np.float64))
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def resample_track(
    lat: np.ndarray,
    lon: np.ndarray,
    n_points: int = FINGERPRINT_POINTS,
) -> Tuple[np.ndarray, float]:
    """Resample a GPS track to ``n_points`` equidistant (lat, lon) float32 points.

    Drops NaN rows and consecutive duplicates, computes cumulative Haversine
    distance, then linearly interpolates ``n_points`` equidistant samples.
    Returns ``(pts, total_length_m)``; ``pts`` is empty when < 2 valid points.
    """
    lat_arr = np.asarray(lat, dtype=np.float64).ravel()
    lon_arr = np.asarray(lon, dtype=np.float64).ravel()
    mask = np.isfinite(lat_arr) & np.isfinite(lon_arr)
    lat_arr = lat_arr[mask]
    lon_arr = lon_arr[mask]
    if lat_arr.size < 2:
        return np.empty((0, 2), dtype=np.float32), 0.0

    # Drop consecutive duplicates (identical lat AND lon)
    keep = np.ones(lat_arr.size, dtype=bool)
    same = (np.diff(lat_arr) == 0.0) & (np.diff(lon_arr) == 0.0)
    keep[1:] = ~same
    lat_arr = lat_arr[keep]
    lon_arr = lon_arr[keep]
    if lat_arr.size < 2:
        return np.empty((0, 2), dtype=np.float32), 0.0

    step_m = haversine_m(lat_arr[:-1], lon_arr[:-1], lat_arr[1:], lon_arr[1:])
    cum = np.concatenate([[0.0], np.cumsum(step_m)])
    total_m = float(cum[-1])
    if total_m <= 0.0:
        pts = np.column_stack([lat_arr, lon_arr]).astype(np.float32)
        return np.repeat(pts[:1], n_points, axis=0), 0.0

    targets = np.linspace(0.0, total_m, n_points)
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, lat_arr.size - 2)
    seg_start = cum[idx]
    seg_span = cum[idx + 1] - seg_start
    t = np.where(seg_span > 0.0, (targets - seg_start) / np.maximum(seg_span, 1e-12), 0.0)
    t = np.clip(t, 0.0, 1.0)
    lat_i = lat_arr[idx] + t * (lat_arr[idx + 1] - lat_arr[idx])
    lon_i = lon_arr[idx] + t * (lon_arr[idx + 1] - lon_arr[idx])
    pts = np.column_stack([lat_i, lon_i]).astype(np.float32)
    return pts, total_m


def _polyline_length_m(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(haversine_m(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1]).sum())


def classify_route_shape(pts: np.ndarray) -> str:
    """Classify a resampled track as ``loop``, ``out_and_back`` or ``point_to_point``."""
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(arr) < 4:
        return "point_to_point"
    start_end_m = float(haversine_m(arr[0, 0], arr[0, 1], arr[-1, 0], arr[-1, 1]))
    if start_end_m >= LOOP_CLOSE_M:
        return "point_to_point"
    # Midpoint-symmetric retrace: an out-and-back retraces its outbound leg in
    # reverse, so pts[i] ~= pts[n-1-i]; a loop keeps opposite sides apart.
    n = len(arr)
    half = n // 2
    fwd = arr[:half]
    rev = arr[::-1][:half]
    retrace_m = float(np.mean(haversine_m(fwd[:, 0], fwd[:, 1], rev[:, 0], rev[:, 1])))
    length_m = _polyline_length_m(arr)
    if retrace_m <= max(30.0, 0.10 * length_m):
        return "out_and_back"
    return "loop"


def encode_points_b64(pts: np.ndarray) -> str:
    """Encode an Nx2 point array as base64 of raw float32 bytes (VARCHAR-safe)."""
    arr = np.ascontiguousarray(np.asarray(pts, dtype=np.float32).reshape(-1, 2))
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_points_b64(text: str) -> np.ndarray:
    """Decode a base64 float32 point blob back into an Nx2 float32 array."""
    if not text:
        return np.empty((0, 2), dtype=np.float32)
    raw = base64.b64decode(str(text).encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.float32)
    if arr.size % 2 != 0:
        return np.empty((0, 2), dtype=np.float32)
    return arr.reshape(-1, 2).copy()


def build_route_fingerprint(
    activity_id: str,
    sport: str,
    *,
    ts_df: Optional[pd.DataFrame] = None,
    polyline: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build a one-row route fingerprint dict from timeseries GPS or a encoded polyline."""
    lat: Optional[np.ndarray] = None
    lon: Optional[np.ndarray] = None
    if ts_df is not None and not ts_df.empty and {"lat", "lon"}.issubset(ts_df.columns):
        lat = pd.to_numeric(ts_df["lat"], errors="coerce").to_numpy(dtype=np.float64)
        lon = pd.to_numeric(ts_df["lon"], errors="coerce").to_numpy(dtype=np.float64)
        if int(np.isfinite(lat).sum()) < 2:
            lat = None
            lon = None
    if lat is None and polyline:
        decoded = decode_google_polyline(str(polyline))
        if len(decoded) >= 2:
            lat = decoded[:, 0]
            lon = decoded[:, 1]
    if lat is None or lon is None:
        return None
    pts, total_m = resample_track(lat, lon)
    if len(pts) < 2 or total_m < MIN_TRACK_LENGTH_M:
        return None
    pts64 = pts.astype(np.float64)
    return {
        "activityId": str(activity_id),
        "sport": normalize_sport_type(sport),
        "ptsB64": encode_points_b64(pts),
        "minLat": float(pts64[:, 0].min()),
        "minLon": float(pts64[:, 1].min()),
        "maxLat": float(pts64[:, 0].max()),
        "maxLon": float(pts64[:, 1].max()),
        "centroidLat": float(pts64[:, 0].mean()),
        "centroidLon": float(pts64[:, 1].mean()),
        "startLat": float(pts64[0, 0]),
        "startLon": float(pts64[0, 1]),
        "endLat": float(pts64[-1, 0]),
        "endLon": float(pts64[-1, 1]),
        "lengthM": float(total_m),
        "routeShape": classify_route_shape(pts64),
    }


def _pairwise_distance_m(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Equirectangular-scaled pairwise distance matrix (m) between two point sets."""
    lat_ref = math.radians(float(np.mean(np.concatenate([a[:, 0], b[:, 0]]))))
    cos_lat = math.cos(lat_ref)
    ax = np.radians(a[:, 1]) * EARTH_RADIUS_M * cos_lat
    ay = np.radians(a[:, 0]) * EARTH_RADIUS_M
    bx = np.radians(b[:, 1]) * EARTH_RADIUS_M * cos_lat
    by = np.radians(b[:, 0]) * EARTH_RADIUS_M
    dx = ax[:, None] - bx[None, :]
    dy = ay[:, None] - by[None, :]
    return np.sqrt(dx * dx + dy * dy)


def _aligned_cost_m(d: np.ndarray, reverse: bool) -> float:
    """Mean order-aligned distance: point i of A vs its progress-correspondent in B."""
    n_a, n_b = d.shape
    if n_a == 0 or n_b == 0:
        return float("inf")
    idx_b = np.round(np.linspace(0, n_b - 1, n_a)).astype(int)
    if reverse:
        idx_b = idx_b[::-1]
    return float(np.mean(d[np.arange(n_a), idx_b]))


def compare_fingerprints(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    *,
    corridor_m: float = CORRIDOR_DEFAULT_M,
) -> Dict[str, Any]:
    """Compare two resampled tracks: Chamfer distance, corridor overlap, direction.

    Returns ``chamfer_m`` (min of forward-aligned, reversed-aligned and symmetric
    set-based Chamfer), ``overlap_ratio`` (bidirectional corridor overlap) and
    ``direction`` (``same`` | ``reversed``).
    """
    a = np.asarray(pts_a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(pts_b, dtype=np.float64).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0:
        return {"chamfer_m": float("inf"), "overlap_ratio": 0.0, "direction": "same"}
    d = _pairwise_distance_m(a, b)
    fwd = _aligned_cost_m(d, reverse=False)
    rev = _aligned_cost_m(d, reverse=True)
    row_min = d.min(axis=1)
    col_min = d.min(axis=0)
    set_chamfer = 0.5 * (float(row_min.mean()) + float(col_min.mean()))
    chamfer_m = min(fwd, rev, set_chamfer)
    direction = "same" if fwd <= rev else "reversed"
    frac_a = float(np.mean(row_min <= corridor_m))
    frac_b = float(np.mean(col_min <= corridor_m))
    return {
        "chamfer_m": float(chamfer_m),
        "overlap_ratio": min(frac_a, frac_b),
        "direction": direction,
    }


def _norm(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if value >= hi else 0.0
    return float(min(1.0, max(0.0, (value - lo) / (hi - lo))))


def _norm_inv(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if value <= lo else 0.0
    return float(min(1.0, max(0.0, (hi - value) / (hi - lo))))


def classify_geo_match(
    chamfer_m: float,
    overlap_ratio: float,
    len_ratio: float,
    ascent_diff_ratio: float,
) -> Tuple[Optional[str], float]:
    """Classify a geographic match into ``Parcours identique/proche/Partiel`` + score."""
    if (
        chamfer_m <= 30.0
        and overlap_ratio >= 0.80
        and len_ratio >= 0.70
        and ascent_diff_ratio <= 0.35
    ):
        quality = (
            0.45 * _norm(overlap_ratio, 0.80, 1.0)
            + 0.35 * _norm_inv(chamfer_m, 0.0, 30.0)
            + 0.20 * _norm(len_ratio, 0.70, 1.0)
        )
        return "Parcours identique", round(85.0 + 15.0 * quality, 1)
    if chamfer_m <= 100.0 and overlap_ratio >= 0.50 and len_ratio >= 0.60:
        quality = 0.5 * _norm(overlap_ratio, 0.50, 0.80) + 0.5 * _norm_inv(chamfer_m, 30.0, 100.0)
        return "Parcours proche", round(55.0 + 30.0 * quality, 1)
    if overlap_ratio >= 0.35 and chamfer_m <= 150.0:
        quality = 0.5 * _norm(overlap_ratio, 0.35, 0.50) + 0.5 * _norm_inv(chamfer_m, 100.0, 150.0)
        return "Partiel", round(35.0 + 20.0 * quality, 1)
    return None, 0.0


def cluster_route_fingerprints(
    fp_df: pd.DataFrame,
    *,
    max_chamfer_m: float = 30.0,
    min_overlap: float = 0.80,
) -> Dict[str, str]:
    """Union-Find clustering of route fingerprints within each canonical sport.

    Prefilters candidate pairs by centroid distance (< 3 km) and length ratio
    (>= 0.7), then unions pairs passing the Chamfer/overlap thresholds.
    Returns ``{activityId: routeClusterId}`` for clusters with >= 2 activities only.
    """
    if fp_df.empty or "activityId" not in fp_df.columns or "ptsB64" not in fp_df.columns:
        return {}
    df = fp_df.copy()
    df["activityId"] = df["activityId"].astype(str)
    if "sport" not in df.columns:
        df["sport"] = "OTHER"
    df["sport"] = df["sport"].map(normalize_sport_type)

    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    assignments: Dict[str, str] = {}
    for sport, group in df.groupby("sport", sort=True):
        ids = group["activityId"].tolist()
        for aid in ids:
            parent.setdefault(aid, aid)
        pts_map = {
            str(row["activityId"]): decode_points_b64(row["ptsB64"])
            for _, row in group.iterrows()
            if isinstance(row.get("ptsB64"), str) and row.get("ptsB64")
        }
        centroids = group[["centroidLat", "centroidLon"]].to_numpy(dtype=np.float64)
        lengths = pd.to_numeric(group["lengthM"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        n = len(group)
        if n < 2:
            continue
        # Vectorized centroid prefilter (< 3 km) and length ratio (>= 0.7)
        d_centroid = haversine_m(
            centroids[:, 0][:, None],
            centroids[:, 1][:, None],
            centroids[:, 0][None, :],
            centroids[:, 1][None, :],
        )
        len_arr = np.maximum(lengths, 1.0)
        len_ratio = np.minimum(len_arr[:, None], len_arr[None, :]) / np.maximum(len_arr[:, None], len_arr[None, :])
        candidate = (d_centroid < 3000.0) & (len_ratio >= 0.70)
        np.fill_diagonal(candidate, False)
        for i in range(n):
            for j in range(i + 1, n):
                if not candidate[i, j]:
                    continue
                aid_i, aid_j = ids[i], ids[j]
                pts_i = pts_map.get(aid_i)
                pts_j = pts_map.get(aid_j)
                if pts_i is None or pts_j is None or len(pts_i) == 0 or len(pts_j) == 0:
                    continue
                cmp_res = compare_fingerprints(pts_i, pts_j)
                if cmp_res["chamfer_m"] <= max_chamfer_m and cmp_res["overlap_ratio"] >= min_overlap:
                    union(aid_i, aid_j)
        # Collect clusters with >= 2 members
        clusters: Dict[str, list[str]] = {}
        for aid in ids:
            clusters.setdefault(find(aid), []).append(aid)
        recurring = [members for members in clusters.values() if len(members) >= 2]
        recurring.sort(key=lambda m: (-len(m), min(m)))
        for rank, members in enumerate(recurring, start=1):
            cluster_id = f"{sport}_R{rank:02d}"
            for aid in members:
                assignments[aid] = cluster_id
    return assignments
