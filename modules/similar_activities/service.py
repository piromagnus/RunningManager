"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

SimilarActivitiesService: incremental route-fingerprint persistence, strict
same-sport similar-activity search (geo / profile / both modes) with optional
±HRR intensity control, lazy Pa:HR decoupling enrichment, longitudinal trends,
and recurring-route clustering. All queries target the DuckDB/Parquet store and
stay well under the 30 ms interactive budget on cached fingerprints.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from core.sports import normalize_sport_type, resolve_series_sports, sport_label
from modules.similar_activities.fingerprint import (
    build_route_fingerprint,
    classify_geo_match,
    cluster_route_fingerprints,
    compare_fingerprints,
    decode_points_b64,
    haversine_m,
)
from modules.similar_activities.progression import (
    DEFAULT_HRR_BAND,
    MIN_DISTANCE_KM,
    MIN_MOVING_SEC,
    compute_activity_aerobic_decoupling,
    compute_activity_progression_metrics,
    compute_longitudinal_trend,
    fit_sport_hr_slope,
    profile_gates_for,
    score_profile_similarity,
)

FINGERPRINT_DATASET = "route_fingerprints"
TREND_METRICS = ("gapSpeedKmh", "efGap", "avgHr", "paHrPct")
GEO_CENTROID_PREFILTER_M = 10_000.0
GEO_FP_COLUMNS = ("sport", "ptsB64", "centroidLat", "centroidLon", "lengthM", "routeShape")
PA_HR_MIN_MOVING_SEC = 2700.0
PA_HR_MAX_ACTIVITIES = 25
MODULE_ID = "similar_activities"
NO_GPS_CONFIG_KEY = "no_gps_activity_ids"
NO_GPS_CACHE_CAP = 5000


def _f0(value: Any, default: float = 0.0) -> float:
    """Coerce a scalar to float, falling back to ``default`` on NaN/None (fast path)."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


class SimilarActivitiesService:
    """Query & persistence service for the similar_activities module."""

    def __init__(self, api: Any) -> None:
        self.api = api
        self._hr_cache: Dict[str, tuple[float, float]] = {}
        self._deq_factor_cache: Optional[float] = None
        self._no_gps_cache: Optional[set[str]] = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def activities_for(self, athlete_id: str) -> pd.DataFrame:
        """Return the athlete's activities with a canonical ``sport`` column."""
        acts = self.api.store.read_csv("activities.csv")
        if acts.empty or "activityId" not in acts.columns:
            return pd.DataFrame()
        if "athleteId" in acts.columns:
            acts = acts[acts["athleteId"].astype(str) == str(athlete_id)].copy()
        if acts.empty:
            return acts
        acts["activityId"] = acts["activityId"].astype(str)
        acts["sport"] = resolve_series_sports(acts)
        return acts

    def _hr_zones(self, athlete_id: str) -> tuple[float, float]:
        cached = self._hr_cache.get(str(athlete_id))
        if cached is not None:
            return cached
        ath = self.api.store.read_csv("athlete.csv")
        hr_rest, hr_max = 55.0, 195.0
        if not ath.empty and "athleteId" in ath.columns:
            row = ath[ath["athleteId"].astype(str) == str(athlete_id)]
            if not row.empty:
                hr_rest = _f0(row.iloc[0].get("hrRest"), 55.0)
                hr_max = _f0(row.iloc[0].get("hrMax"), 195.0)
        self._hr_cache[str(athlete_id)] = (hr_rest, hr_max)
        return hr_rest, hr_max

    def _distance_eq_factor(self) -> float:
        if self._deq_factor_cache is not None:
            return self._deq_factor_cache
        settings = self.api.store.read_csv("settings.csv")
        factor = 0.01
        if not settings.empty and "distanceEqFactor" in settings.columns:
            value = pd.to_numeric(settings["distanceEqFactor"], errors="coerce").dropna()
            if not value.empty:
                factor = float(value.iloc[0])
        self._deq_factor_cache = factor
        return factor

    def _read_fingerprints(
        self,
        activity_ids: Sequence[str],
        *,
        columns: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        ids = [str(a) for a in activity_ids if str(a)]
        if not ids:
            return pd.DataFrame()
        if columns:
            try:
                return self.api.store.read_activity_dataset_batch(FINGERPRINT_DATASET, ids, columns=list(columns))
            except Exception:
                pass  # Older dataset without projected columns -> full read fallback.
        return self.api.store.read_activity_dataset_batch(FINGERPRINT_DATASET, ids)

    # ------------------------------------------------------------------
    # Negative cache: activities without exploitable GPS (persisted in the
    # module config so queries never re-scan the timeseries parquet for them)
    # ------------------------------------------------------------------
    def _load_no_gps_cache(self) -> set[str]:
        if self._no_gps_cache is None:
            try:
                cfg = self.api.store.get_module_config(MODULE_ID)
                raw = str(cfg.get(NO_GPS_CONFIG_KEY, "") or "")
                self._no_gps_cache = {s for s in raw.split(",") if s}
            except Exception:
                self._no_gps_cache = set()
        return self._no_gps_cache

    def _update_no_gps_cache(self, *, add: set[str], remove: set[str]) -> None:
        if not add and not remove:
            return
        cache = (self._load_no_gps_cache() - remove) | add
        self._no_gps_cache = cache
        try:
            cfg = self.api.store.get_module_config(MODULE_ID)
            cfg[NO_GPS_CONFIG_KEY] = ",".join(sorted(cache)[:NO_GPS_CACHE_CAP])
            self.api.store.set_module_config(MODULE_ID, cfg)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Fingerprint persistence
    # ------------------------------------------------------------------
    def ensure_fingerprints(
        self,
        athlete_id: str,
        *,
        force: bool = False,
        activity_ids: Optional[Sequence[str]] = None,
        _acts: Optional[pd.DataFrame] = None,
        _columns: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Incrementally build & persist route fingerprints for the athlete.

        Reads ``timeseries`` GPS in batch (polyline fallback), builds fingerprints
        for activities missing from the ``route_fingerprints`` dataset and merges
        them via ``write_activity_dataset_batch``. ``force=True`` rebuilds all of
        the athlete's fingerprints (other athletes' rows are preserved).
        ``_columns`` projects the returned frame (query paths only; the force
        merge always reads full rows to avoid data loss).
        """
        acts = _acts if _acts is not None else self.activities_for(athlete_id)
        if acts.empty:
            return pd.DataFrame()
        if activity_ids is not None:
            wanted = {str(a) for a in activity_ids}
            acts = acts[acts["activityId"].isin(wanted)]
            if acts.empty:
                return pd.DataFrame()
        acts_ids = acts["activityId"].tolist()
        # Explicit rebuilds (force / import hook) bypass the negative cache so
        # re-imported activities with new GPS data are retried.
        bypass_cache = force or activity_ids is not None

        if force:
            existing = self._read_fingerprints(acts_ids)  # full rows for safe merge
            to_build = acts
            keep = (
                existing[~existing["activityId"].astype(str).isin(set(acts_ids))]
                if not existing.empty
                else existing
            )
        else:
            existing = self._read_fingerprints(acts_ids, columns=_columns)
            existing_ids = set(existing["activityId"].astype(str)) if not existing.empty else set()
            to_build = acts[~acts["activityId"].isin(existing_ids)]
            if not bypass_cache:
                no_gps = self._load_no_gps_cache()
                if no_gps:
                    to_build = to_build[~to_build["activityId"].isin(no_gps)]
        if to_build.empty:
            return existing if not existing.empty else pd.DataFrame()

        build_ids = to_build["activityId"].tolist()
        ts_batch = self.api.store.read_activity_dataset_batch("timeseries", build_ids, columns=["lat", "lon"])
        ts_groups: Dict[str, pd.DataFrame] = {}
        if not ts_batch.empty and {"lat", "lon"}.issubset(ts_batch.columns):
            for aid, grp in ts_batch.groupby("activityId"):
                ts_groups[str(aid)] = grp

        rows: list[Dict[str, Any]] = []
        for _, row in to_build.iterrows():
            aid = str(row["activityId"])
            polyline = row.get("polyline")
            if polyline is not None and (isinstance(polyline, float) and pd.isna(polyline)):
                polyline = None
            fp = build_route_fingerprint(
                aid,
                str(row.get("sport") or row.get("sportType") or "OTHER"),
                ts_df=ts_groups.get(aid),
                polyline=str(polyline) if polyline else None,
            )
            if fp is not None:
                rows.append(fp)

        built_ids = {str(r["activityId"]) for r in rows}
        failed_ids = set(build_ids) - built_ids
        self._update_no_gps_cache(
            add=failed_ids,
            remove=built_ids if bypass_cache else set(),
        )
        if not rows:
            return existing if not existing.empty else pd.DataFrame()

        new_df = pd.DataFrame(rows)
        if force:
            combined = pd.concat([keep, new_df], ignore_index=True) if not keep.empty else new_df
            self.api.store.write_activity_dataset_batch(FINGERPRINT_DATASET, combined, replace_all=True)
        else:
            self.api.store.write_activity_dataset_batch(FINGERPRINT_DATASET, new_df, replace_all=False)
        return self._read_fingerprints(acts_ids, columns=_columns)

    # ------------------------------------------------------------------
    # Progression enrichment
    # ------------------------------------------------------------------
    def _compute_pa_hr_batch(self, activity_ids: Sequence[str]) -> Dict[str, float]:
        """Lazy Pa:HR decoupling for a small subset of long activities."""
        ids = [str(a) for a in activity_ids if str(a)][:PA_HR_MAX_ACTIVITIES]
        if not ids:
            return {}
        batch = self.api.store.read_activity_dataset_batch(
            "timeseries",
            ids,
            columns=["timestamp", "hr", "paceKmh", "elevationM", "lat", "lon"],
        )
        if batch.empty or "timestamp" not in batch.columns:
            return {}
        out: Dict[str, float] = {}
        for aid, grp in batch.groupby("activityId"):
            value = compute_activity_aerobic_decoupling(grp)
            if value is not None:
                out[str(aid)] = float(value)
        return out

    def progression_for(
        self,
        athlete_id: str,
        activity_ids: Sequence[str],
        *,
        target_hr: Optional[float] = None,
        include_decoupling: bool = True,
        _acts: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Enrich the given activities with progression metrics (+ lazy Pa:HR)."""
        acts = _acts if _acts is not None else self.activities_for(athlete_id)
        if acts.empty:
            return pd.DataFrame()
        wanted = {str(a) for a in activity_ids}
        subset = acts[acts["activityId"].isin(wanted)].copy()
        if subset.empty:
            return subset
        hr_rest, hr_max = self._hr_zones(athlete_id)
        slope = fit_sport_hr_slope(subset)
        enriched = compute_activity_progression_metrics(
            subset,
            hr_rest=hr_rest,
            hr_max=hr_max,
            sport_hr_slope=slope,
            target_hr=target_hr,
            distance_eq_factor=self._distance_eq_factor(),
        )
        if include_decoupling:
            pa_hr = self._compute_pa_hr_batch(enriched["activityId"].tolist())
            enriched["paHrPct"] = enriched["activityId"].map(pa_hr)
        else:
            enriched["paHrPct"] = np.nan
        return enriched

    # ------------------------------------------------------------------
    # Similarity search
    # ------------------------------------------------------------------
    def find_similar(
        self,
        athlete_id: str,
        activity_id: str,
        *,
        mode: str = "both",
        same_intensity: bool = False,
        hrr_band: float = DEFAULT_HRR_BAND,
        max_results: int = 25,
        include_decoupling: bool = True,
    ) -> Dict[str, Any]:
        """Find comparable activities for ``activity_id`` under strict gates.

        Modes: ``geo`` (Parcours identique/proche), ``profile`` (distance + D+
        + steepness + duration gates), ``both`` (union ranked by composite
        score). Hard gate: exact same canonical sport only. Returns
        ``{current, matches, trends, query_ms, comparability_note}``; ``matches``
        includes the current activity flagged ``isCurrent=True``. Pa:HR
        decoupling is computed lazily for the matched long outings only
        (``include_decoupling=False`` skips it to keep the query < 30 ms).
        """
        t0 = time.perf_counter()
        mode = mode if mode in {"geo", "profile", "both"} else "both"
        acts = self.activities_for(athlete_id)
        empty_result: Dict[str, Any] = {
            "current": None,
            "matches": pd.DataFrame(),
            "trends": {},
            "query_ms": 0.0,
            "comparability_note": "Activité introuvable.",
        }
        if acts.empty:
            empty_result["query_ms"] = (time.perf_counter() - t0) * 1000.0
            return empty_result
        target_rows = acts[acts["activityId"] == str(activity_id)]
        if target_rows.empty:
            empty_result["query_ms"] = (time.perf_counter() - t0) * 1000.0
            return empty_result
        target = target_rows.iloc[0]
        target_sport = normalize_sport_type(target.get("sport"))

        cands = acts[(acts["sport"] == target_sport) & (acts["activityId"] != str(activity_id))].copy()
        c_dist = pd.to_numeric(cands.get("distanceKm", pd.Series(np.nan, index=cands.index)), errors="coerce")
        c_move = pd.to_numeric(cands.get("movingSec", pd.Series(np.nan, index=cands.index)), errors="coerce")
        cands = cands[(c_dist >= MIN_DISTANCE_KM) & (c_move >= MIN_MOVING_SEC)]

        # Enrich target + candidates with progression metrics (Iso-FC target = current avgHr).
        target_hr = pd.to_numeric(pd.Series([target.get("avgHr")]), errors="coerce").iloc[0]
        target_hr = float(target_hr) if pd.notna(target_hr) else None
        enriched = self.progression_for(
            athlete_id,
            [str(activity_id), *cands["activityId"].tolist()],
            target_hr=target_hr,
            include_decoupling=False,
            _acts=acts,
        )
        if enriched.empty:
            empty_result["query_ms"] = (time.perf_counter() - t0) * 1000.0
            empty_result["comparability_note"] = "Métriques indisponibles pour cette activité."
            return empty_result
        enr_target = enriched[enriched["activityId"] == str(activity_id)]
        enr_cands = enriched[enriched["activityId"] != str(activity_id)].copy()

        # ---- Mode B: profile similarity --------------------------------
        band = float(hrr_band) if same_intensity else None
        prof = score_profile_similarity(
            enr_target.iloc[0] if not enr_target.empty else target,
            enr_cands,
            sport=target_sport,
            hrr_band=band,
        )

        # ---- Mode A: geographic fingerprint matching -------------------
        geo_rows: Dict[str, Dict[str, Any]] = {}
        fp_df = pd.DataFrame()
        target_has_fp = False
        if mode in {"geo", "both"}:
            fp_df = self.ensure_fingerprints(athlete_id, _acts=acts, _columns=GEO_FP_COLUMNS)
            if not fp_df.empty and "ptsB64" in fp_df.columns:
                fp_df = fp_df.copy()
                fp_df["activityId"] = fp_df["activityId"].astype(str)
                target_fp = fp_df[fp_df["activityId"] == str(activity_id)]
                if not target_fp.empty:
                    target_has_fp = True
                    t_row = target_fp.iloc[0]
                    t_pts = decode_points_b64(t_row["ptsB64"])
                    t_lat, t_lon = _f0(t_row["centroidLat"]), _f0(t_row["centroidLon"])
                    t_len = _f0(t_row["lengthM"])
                    t_ascent = _f0(target.get("ascentM"))
                    cand_fp = fp_df[fp_df["activityId"].isin(enr_cands["activityId"])]
                    if not cand_fp.empty:
                        # Vectorized centroid prefilter (< 10 km) before any decode.
                        c_lats = pd.to_numeric(cand_fp["centroidLat"], errors="coerce").to_numpy(dtype=np.float64)
                        c_lons = pd.to_numeric(cand_fp["centroidLon"], errors="coerce").to_numpy(dtype=np.float64)
                        d_centroid = haversine_m(t_lat, t_lon, c_lats, c_lons)
                        cand_fp = cand_fp[np.asarray(d_centroid) <= GEO_CENTROID_PREFILTER_M]
                    ascent_map = dict(
                        zip(
                            enr_cands["activityId"].astype(str),
                            pd.to_numeric(enr_cands.get("ascentM"), errors="coerce").fillna(0.0),
                        )
                    )
                    for _, f_row in cand_fp.iterrows():
                        aid = str(f_row["activityId"])
                        c_pts = decode_points_b64(f_row["ptsB64"])
                        if len(t_pts) == 0 or len(c_pts) == 0:
                            continue
                        cmp_res = compare_fingerprints(t_pts, c_pts)
                        c_len = _f0(f_row["lengthM"])
                        len_ratio = min(t_len, c_len) / max(t_len, c_len, 1e-9)
                        c_ascent = ascent_map.get(aid, 0.0)
                        ascent_diff = abs(t_ascent - c_ascent) / max(t_ascent, c_ascent, 50.0)
                        badge, geo_score = classify_geo_match(
                            cmp_res["chamfer_m"], cmp_res["overlap_ratio"], len_ratio, ascent_diff
                        )
                        if badge is not None:
                            geo_rows[aid] = {
                                "geoBadge": badge,
                                "geoScore": geo_score,
                                "chamferM": round(float(cmp_res["chamfer_m"]), 1),
                                "overlapRatio": round(float(cmp_res["overlap_ratio"]), 3),
                                "direction": cmp_res["direction"],
                                "lenRatio": round(float(len_ratio), 3),
                            }

        # ---- Combine per mode ------------------------------------------
        matches = enr_cands.copy()
        if geo_rows:
            geo_df = pd.DataFrame.from_dict(geo_rows, orient="index").rename_axis("activityId").reset_index()
            geo_df["activityId"] = geo_df["activityId"].astype(str)
            matches = matches.merge(geo_df, on="activityId", how="left")
        for col, default in (
            ("geoBadge", ""),
            ("direction", ""),
            ("geoScore", 0.0),
            ("chamferM", np.nan),
            ("overlapRatio", np.nan),
            ("lenRatio", np.nan),
        ):
            if col not in matches.columns:
                matches[col] = default
        matches["geoBadge"] = matches["geoBadge"].fillna("").astype(str)
        matches["direction"] = matches["direction"].fillna("").astype(str)
        matches["geoScore"] = pd.to_numeric(matches["geoScore"], errors="coerce").fillna(0.0)
        if "profileScore" not in matches.columns or "profileMatch" not in matches.columns:
            matches = matches.merge(
                prof[["activityId", "profileScore", "profileMatch"]], on="activityId", how="left"
            )
        matches["profileMatch"] = matches["profileMatch"].fillna(False).astype(bool)
        matches["profileScore"] = pd.to_numeric(matches["profileScore"], errors="coerce").fillna(0.0)

        geo_hit = matches["geoBadge"] != ""
        prof_hit = matches["profileMatch"]
        if mode == "geo":
            keep_mask = geo_hit
            matches["similarityScore"] = matches["geoScore"]
        elif mode == "profile":
            keep_mask = prof_hit
            matches["similarityScore"] = matches["profileScore"].where(prof_hit, 0.0)
        else:
            keep_mask = geo_hit | prof_hit
            matches["similarityScore"] = (
                0.5 * matches["geoScore"] + 0.5 * matches["profileScore"].where(prof_hit, 0.0)
            ).round(1)
        matches = matches[keep_mask].copy()

        def _badge(row: pd.Series) -> str:
            parts: list[str] = []
            if mode in {"geo", "both"} and row.get("geoBadge"):
                parts.append(str(row["geoBadge"]))
            if mode in {"profile", "both"} and bool(row.get("profileMatch")):
                parts.append("Profil similaire")
            return " + ".join(parts)

        if len(matches):
            matches["matchBadge"] = matches.apply(_badge, axis=1)
        else:
            matches["matchBadge"] = ""
        matches = matches.sort_values("similarityScore", ascending=False).head(max_results)

        # Append the current activity (flagged) for charts & trends.
        current_row = enr_target.copy() if not enr_target.empty else pd.DataFrame([target])
        for col in matches.columns:
            if col not in current_row.columns:
                current_row[col] = np.nan
        current_row["isCurrent"] = True
        current_row["matchBadge"] = "Séance actuelle"
        current_row["similarityScore"] = 100.0
        current_row["geoBadge"] = ""
        current_row["direction"] = ""
        matches["isCurrent"] = False
        matches = pd.concat([matches, current_row], ignore_index=True)

        # Lazy Pa:HR decoupling on the matched long outings only (>= 45 min).
        if include_decoupling:
            moving = pd.to_numeric(matches.get("movingSec"), errors="coerce")
            long_ids = matches.loc[moving >= PA_HR_MIN_MOVING_SEC, "activityId"].tolist()
            pa_hr = self._compute_pa_hr_batch(long_ids)
            if pa_hr:
                matches["paHrPct"] = matches["activityId"].map(pa_hr)
        if "paHrPct" not in matches.columns:
            matches["paHrPct"] = np.nan

        trends = {
            metric: compute_longitudinal_trend(matches, metric, current_activity_id=str(activity_id))
            for metric in TREND_METRICS
            if metric in matches.columns
        }

        gates = profile_gates_for(target_sport)
        note_parts = [
            f"Comparaison strictement limitée au sport {sport_label(target_sport)} ({target_sport}) : "
            f"{int(keep_mask.sum())} sortie(s) comparable(s) sur {len(cands)} candidates.",
            f"Portes profil : distance ±{gates['dist_tol'] * 100:.0f} %, "
            f"D+ ±{gates['ascent_tol'] * 100:.0f} % (+{gates['ascent_offset_m']:.0f} m), "
            f"durée ±{gates['duration_tol'] * 100:.0f} %.",
        ]
        if same_intensity:
            note_parts.append(f"Intensité contrôlée : |Δ%HRR| ≤ {float(hrr_band) * 100:.0f} %.")
        if mode in {"geo", "both"} and not target_has_fp:
            note_parts.append("Empreinte GPS absente pour cette activité : mode parcours indisponible.")
        comparability_note = " ".join(note_parts)

        current_dict = {
            "activityId": str(activity_id),
            "name": str(target.get("name") or ""),
            "sport": target_sport,
            "startTime": str(target.get("startTime") or ""),
            "distanceKm": _f0(target.get("distanceKm")),
            "ascentM": _f0(target.get("ascentM")),
            "avgHr": target_hr,
        }
        return {
            "current": current_dict,
            "matches": matches,
            "trends": trends,
            "query_ms": (time.perf_counter() - t0) * 1000.0,
            "comparability_note": comparability_note,
        }

    # ------------------------------------------------------------------
    # Recurring routes
    # ------------------------------------------------------------------
    def list_recurring_routes(
        self,
        athlete_id: str,
        *,
        sport: Optional[Any] = None,
    ) -> pd.DataFrame:
        """Cluster cached fingerprints into recurring routes (>= 2 outings)."""
        columns = [
            "routeClusterId",
            "sport",
            "count",
            "name",
            "distanceKm",
            "ascentM",
            "firstDate",
            "lastDate",
            "spanDays",
            "firstEfGap",
            "lastEfGap",
            "efDeltaPct",
            "activity_ids",
        ]
        fp_df = self.ensure_fingerprints(athlete_id, _columns=GEO_FP_COLUMNS)
        if fp_df.empty:
            return pd.DataFrame(columns=columns)
        fp_df = fp_df.copy()
        fp_df["sport"] = fp_df.get("sport", pd.Series("OTHER", index=fp_df.index)).map(normalize_sport_type)
        if sport is not None:
            if isinstance(sport, str):
                wanted = {normalize_sport_type(sport)}
            else:
                wanted = {normalize_sport_type(s) for s in sport}
            fp_df = fp_df[fp_df["sport"].isin(wanted)]
        if fp_df.empty:
            return pd.DataFrame(columns=columns)

        assignments = cluster_route_fingerprints(fp_df)
        if not assignments:
            return pd.DataFrame(columns=columns)
        acts = self.activities_for(athlete_id)
        if acts.empty:
            return pd.DataFrame(columns=columns)

        cluster_members: Dict[str, list[str]] = {}
        for aid, cid in assignments.items():
            cluster_members.setdefault(cid, []).append(aid)

        rows: list[Dict[str, Any]] = []
        for cid, members in cluster_members.items():
            member_acts = acts[acts["activityId"].isin(members)].copy()
            if len(member_acts) < 2:
                continue
            enriched = self.progression_for(athlete_id, members, include_decoupling=False)
            if enriched.empty:
                continue
            enriched["_date"] = pd.to_datetime(enriched.get("startTime"), errors="coerce", format="mixed", utc=True)
            enriched = enriched.sort_values("_date")
            dates = enriched["_date"].dropna()
            ef = pd.to_numeric(enriched.get("efGap"), errors="coerce")
            first_ef = float(ef.iloc[0]) if len(ef) and pd.notna(ef.iloc[0]) else np.nan
            last_ef = float(ef.iloc[-1]) if len(ef) and pd.notna(ef.iloc[-1]) else np.nan
            if pd.notna(first_ef) and first_ef != 0 and pd.notna(last_ef):
                ef_delta = (last_ef - first_ef) / abs(first_ef) * 100.0
            else:
                ef_delta = np.nan
            names = enriched.get("name", pd.Series("", index=enriched.index)).fillna("").astype(str)
            rep_name = names.mode().iloc[0] if not names.mode().empty else str(names.iloc[-1])
            dist = pd.to_numeric(enriched.get("distanceKm"), errors="coerce")
            asc = pd.to_numeric(enriched.get("ascentM"), errors="coerce")
            rows.append(
                {
                    "routeClusterId": cid,
                    "sport": str(enriched.iloc[0].get("sport") or "OTHER"),
                    "count": int(len(enriched)),
                    "name": rep_name,
                    "distanceKm": round(float(dist.median()), 2) if dist.notna().any() else np.nan,
                    "ascentM": round(float(asc.median()), 1) if asc.notna().any() else np.nan,
                    "firstDate": dates.iloc[0].strftime("%Y-%m-%d") if len(dates) else "",
                    "lastDate": dates.iloc[-1].strftime("%Y-%m-%d") if len(dates) else "",
                    "spanDays": int((dates.iloc[-1] - dates.iloc[0]).days) if len(dates) > 1 else 0,
                    "firstEfGap": round(first_ef, 4) if pd.notna(first_ef) else np.nan,
                    "lastEfGap": round(last_ef, 4) if pd.notna(last_ef) else np.nan,
                    "efDeltaPct": round(float(ef_delta), 1) if pd.notna(ef_delta) else np.nan,
                    "activity_ids": list(enriched["activityId"].astype(str)),
                }
            )
        if not rows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(rows, columns=columns).sort_values(
            ["count", "lastDate"], ascending=[False, False]
        ).reset_index(drop=True)
