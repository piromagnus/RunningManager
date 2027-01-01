"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import datetime as dt
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from persistence.csv_storage import CsvStorage
from services.speed_profile_service import SpeedProfileService
from services.timeseries_service import TimeseriesService

HR_SMOOTHING_WINDOW = 30
MAX_PERSISTED_BORDERS = 4
BORDER_COLUMNS = [f"hrZone_z{i}_upper" for i in range(1, MAX_PERSISTED_BORDERS + 1)]
ZONE_METADATA_COLUMNS = [
    "hrZone_gmm_sample_count",
    "hrZone_gmm_fit_date",
    "hrZone_zone_count",
]
_HIST_SCALE = 10
_HIST_BINS = 3001  # 0.0 .. 300.0 bpm at 0.1 bpm resolution
_HIST_CENTERS = np.arange(_HIST_BINS, dtype=np.float64) / _HIST_SCALE


@dataclass
class _Weighted1DGMM:
    """Lightweight 1D Gaussian mixture fitted on a weighted 0.1-bpm histogram."""

    means_: np.ndarray  # shape (K, 1)
    variances_: np.ndarray  # shape (K,)
    weights_: np.ndarray  # shape (K,)

    def predict(self, x: np.ndarray) -> np.ndarray:
        vals = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        mu = self.means_.reshape(1, -1)
        var = np.maximum(self.variances_.reshape(1, -1), 1e-6)
        log_w = np.log(np.maximum(self.weights_.reshape(1, -1), 1e-300))
        log_p = log_w - 0.5 * (np.log(2.0 * np.pi * var) + ((vals - mu) ** 2) / var)
        return np.argmax(log_p, axis=1)


def _fit_1d_gmm_weighted(
    vals: np.ndarray,
    weights: np.ndarray,
    n_components: int,
    *,
    max_iter: int = 120,
    tol: float = 1e-4,
    reg_covar: float = 1e-6,
) -> Optional[tuple[_Weighted1DGMM, dict[int, int], np.ndarray]]:
    """Vectorized 1D EM on weighted histogram bins (exact 1D GMM, ~30-100x faster)."""
    mask = weights > 0
    vals = vals[mask]
    w = weights[mask].astype(np.float64)
    w_sum = float(w.sum())
    if vals.size < n_components or w_sum < 6:
        return None

    # Pure-NumPy weighted 1D KMeans init (zero sklearn/OpenMP overhead, deterministic)
    if vals.size == n_components:
        mu = np.sort(vals.copy())
        pi = w / w_sum
        var = np.full(n_components, max(float(np.var(vals)) / n_components, reg_covar))
    else:
        # Weighted quantile seeds -> 12 iterations of exact 1D weighted Lloyd KMeans
        cdf = np.cumsum(w) / w_sum
        q_targets = (np.arange(n_components, dtype=np.float64) + 0.5) / n_components
        mu = np.interp(q_targets, cdf, vals).astype(np.float64)
        for _ in range(12):
            mids = 0.5 * (mu[:-1] + mu[1:])
            labels = np.searchsorted(mids, vals)
            new_mu = mu.copy()
            for k in range(n_components):
                kmask = labels == k
                if kmask.any():
                    wk = w[kmask]
                    new_mu[k] = float(np.dot(wk, vals[kmask]) / wk.sum())
            if np.max(np.abs(new_mu - mu)) < 1e-4:
                mu = new_mu
                break
            mu = new_mu

        mids = 0.5 * (mu[:-1] + mu[1:])
        labels = np.searchsorted(mids, vals)
        pi = np.empty(n_components, dtype=np.float64)
        var = np.empty(n_components, dtype=np.float64)
        global_var = max(float(np.average((vals - np.average(vals, weights=w)) ** 2, weights=w)), 1.0)
        for k in range(n_components):
            kmask = labels == k
            wk = w[kmask]
            nk = float(wk.sum())
            if nk > 0:
                pi[k] = nk / w_sum
                var[k] = float(np.dot(wk, (vals[kmask] - mu[k]) ** 2) / nk) + reg_covar
            else:
                pi[k] = 1e-6
                var[k] = global_var / n_components + reg_covar
        pi /= pi.sum()

    prev_ll = -np.inf
    two_pi = 2.0 * np.pi
    for _ in range(max_iter):
        diff = vals[:, None] - mu[None, :]
        log_p = np.log(np.maximum(pi, 1e-300))[None, :] - 0.5 * (
            np.log(two_pi * var)[None, :] + (diff * diff) / var[None, :]
        )
        m_lp = np.max(log_p, axis=1, keepdims=True)
        exp_p = np.exp(log_p - m_lp)
        sum_exp = np.sum(exp_p, axis=1, keepdims=True)
        lse = m_lp + np.log(sum_exp)
        ll = float(np.dot(w, lse[:, 0]) / w_sum)
        resp = exp_p / sum_exp

        w_resp = w[:, None] * resp
        nk = np.sum(w_resp, axis=0)
        safe_nk = np.maximum(nk, 1e-12)
        pi = nk / w_sum
        mu = np.sum(w_resp * vals[:, None], axis=0) / safe_nk
        diff_new = vals[:, None] - mu[None, :]
        var = np.sum(w_resp * (diff_new * diff_new), axis=0) / safe_nk + reg_covar
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    order = np.argsort(mu)
    sorted_means = mu[order]
    gmm = _Weighted1DGMM(
        means_=mu.reshape(-1, 1),
        variances_=var,
        weights_=pi,
    )
    zone_map = {int(component): int(rank + 1) for rank, component in enumerate(order)}
    return gmm, zone_map, sorted_means


def _hr_to_hist(hr_values: np.ndarray) -> np.ndarray:
    """Bin 1D HR samples into a fixed 0.1-bpm integer histogram [0..3000]."""
    clean = hr_values[np.isfinite(hr_values)]
    if clean.size == 0:
        return np.zeros(_HIST_BINS, dtype=np.int64)
    idx = np.clip(np.rint(clean * _HIST_SCALE).astype(np.int64), 0, _HIST_BINS - 1)
    return np.bincount(idx, minlength=_HIST_BINS).astype(np.int64)


def _to_numeric(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _to_int(value: object, default: int) -> int:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(parsed):
        return default
    try:
        return int(parsed)
    except Exception:
        return default


@dataclass
class HrZonesService:
    storage: CsvStorage
    ts_service: TimeseriesService
    speed_profile_service: Optional[SpeedProfileService] = None
    zone_count: int = 5
    window_days: int = 90
    fit_activity_types: Sequence[str] = ("RUN", "TRAIL_RUN")

    def __post_init__(self) -> None:
        # Borders are persisted in fixed columns z1..z4, so we cap to 5 zones.
        self.zone_count = max(2, min(_to_int(self.zone_count, 5), MAX_PERSISTED_BORDERS + 1))
        self.window_days = max(1, _to_int(self.window_days, 90))
        normalized = [str(item).strip().upper() for item in self.fit_activity_types if str(item).strip()]
        self.fit_activity_types = tuple(dict.fromkeys(normalized))

    @property
    def _zones_dir(self) -> str:
        return "hr_zones"

    def compute_zones(self, activity_id: str) -> Optional[tuple[pd.DataFrame, pd.DataFrame]]:
        """Compute per-sample HR zones with GMM and per-zone summary for one activity."""
        computed = self._compute_zones_with_metadata(activity_id)
        if computed is None:
            return None
        return computed["zones_ts_df"], computed["summary_df"]

    def compute_and_store_borders(
        self,
        activity_id: str,
        *,
        athlete_id: Optional[str] = None,
        activity_date: Optional[dt.date] = None,
        hr_speed_shift: Optional[object] = None,
    ) -> Optional[dict[str, object]]:
        computed = self._compute_zones_with_metadata(
            activity_id,
            athlete_id=athlete_id,
            activity_date=activity_date,
            hr_speed_shift=hr_speed_shift,
        )
        if computed is None:
            return None
        self.save_zone_summary(activity_id, computed["summary_df"])
        return self._build_borders_payload(
            borders=computed["borders"],
            zone_count_used=computed["zone_count_used"],
            sample_count=computed["sample_count"],
            fit_date=computed["fit_date"],
        )

    def save_zone_summary(self, activity_id: str, summary_df: pd.DataFrame) -> None:
        relative = f"{self._zones_dir}/{activity_id}.csv"
        self.storage.write_csv(relative, summary_df)

    def load_zone_summary(self, activity_id: str) -> Optional[pd.DataFrame]:
        relative = f"{self._zones_dir}/{activity_id}.csv"
        df = self.storage.read_csv(relative)
        if df.empty:
            return None
        df = _to_numeric(
            df,
            [
                "zone",
                "hr_mean",
                "hr_min",
                "hr_max",
                "time_seconds",
                "avg_speed_kmh",
                "avg_speedeq_kmh",
                "pct_time",
            ],
        )
        return self._ensure_all_zones(df)

    def load_zone_borders(self, activity_id: str) -> Optional[dict[str, object]]:
        metrics_df = self.storage.read_csv("activities_metrics.csv")
        if metrics_df.empty or "activityId" not in metrics_df.columns:
            return None
        match = metrics_df[metrics_df["activityId"].astype(str) == str(activity_id)]
        if match.empty:
            return None
        row = match.iloc[0]
        zone_count = _to_int(row.get("hrZone_zone_count"), self.zone_count)
        zone_count = max(2, min(zone_count, MAX_PERSISTED_BORDERS + 1))
        expected_borders = min(zone_count - 1, MAX_PERSISTED_BORDERS)
        borders: list[float] = []
        for idx in range(1, expected_borders + 1):
            raw = row.get(f"hrZone_z{idx}_upper")
            parsed = pd.to_numeric(pd.Series([raw]), errors="coerce").iloc[0]
            if pd.notna(parsed):
                borders.append(float(parsed))
        if len(borders) != expected_borders:
            return None
        if any(borders[i] >= borders[i + 1] for i in range(len(borders) - 1)):
            return None
        return {"zone_count": zone_count, "borders": borders}

    def has_valid_zone_borders(self, activity_id: str) -> bool:
        return self.load_zone_borders(activity_id) is not None

    def get_or_compute_zones(self, activity_id: str) -> Optional[tuple[pd.DataFrame, pd.DataFrame]]:
        """Return per-sample zone assignments from persisted borders and summary."""
        summary = self.load_zone_summary(activity_id)
        borders = self.load_zone_borders(activity_id)
        if summary is None or summary.empty or borders is None:
            athlete_id, activity_date = self._load_activity_context(activity_id)
            if athlete_id and activity_date:
                last_computed = self._find_last_zone_date(
                    athlete_id=athlete_id,
                    before_date=activity_date,
                )
                from_date = last_computed or activity_date
                self.backfill_borders_from_date(
                    athlete_id=athlete_id,
                    from_date=from_date,
                    to_date=activity_date,
                )
                summary = self.load_zone_summary(activity_id)
                borders = self.load_zone_borders(activity_id)
        if summary is None or summary.empty or borders is None:
            return None
        ts_df = self._prepare_activity_timeseries(activity_id)
        if ts_df is None:
            return None
        working = ts_df.dropna(subset=["hr_smooth"]).copy()
        if working.empty:
            return None
        zone_series = self._assign_zones_from_borders(
            working["hr_smooth"],
            borders["borders"],  # type: ignore[index]
        )
        working["zone"] = pd.to_numeric(zone_series, errors="coerce")
        working = working.dropna(subset=["zone"]).copy()
        if working.empty:
            return None
        working["zone"] = working["zone"].astype(int)
        working["cluster"] = working["zone"] - 1
        working["zone_label"] = working["zone"].map(lambda z: f"Z{z}")
        working = self._compute_durations(working)
        return working, summary

    def backfill_all_borders(self, athlete_id: Optional[str] = None) -> int:
        metrics_df = self.storage.read_csv("activities_metrics.csv")
        if metrics_df.empty or "activityId" not in metrics_df.columns:
            return 0
        metrics_df = self._ensure_border_columns(metrics_df)
        working = metrics_df.copy()
        if athlete_id:
            mask = working.get("athleteId", "").astype(str) == str(athlete_id)
            target_df = working[mask].copy()
        else:
            target_df = working.copy()
        if target_df.empty:
            return 0
        target_df["sort_date"] = pd.to_datetime(target_df.get("startDate"), errors="coerce", format="mixed")
        target_df = target_df.sort_values(["sort_date", "activityId"])
        working, updated = self._backfill_target_rows(working, target_df)
        working, harmonized = self._harmonize_zone_payloads(working, athlete_id=athlete_id)
        updated += harmonized
        self.storage.write_csv("activities_metrics.csv", working)
        return updated

    def backfill_borders_from_date(
        self,
        athlete_id: str,
        from_date: dt.date,
        to_date: Optional[dt.date] = None,
    ) -> int:
        """Backfill zone borders for activities in a date window.

        Args:
            athlete_id: Athlete identifier.
            from_date: Lower inclusive bound.
            to_date: Optional upper inclusive bound. If omitted, processes until latest activity.
        """
        if not athlete_id:
            return 0
        metrics_df = self.storage.read_csv("activities_metrics.csv")
        if metrics_df.empty or "activityId" not in metrics_df.columns:
            return 0
        metrics_df = self._ensure_border_columns(metrics_df)
        working = metrics_df.copy()
        target_df = working[working.get("athleteId", "").astype(str) == str(athlete_id)].copy()
        if target_df.empty:
            return 0
        target_df["sort_date"] = pd.to_datetime(target_df.get("startDate"), errors="coerce", format="mixed")
        target_df = target_df[target_df["sort_date"].notna()]
        target_df = target_df[target_df["sort_date"].dt.date >= from_date]
        if to_date is not None:
            target_df = target_df[target_df["sort_date"].dt.date <= to_date]
        if target_df.empty:
            return 0
        target_df = target_df.sort_values(["sort_date", "activityId"])
        working, updated = self._backfill_target_rows(working, target_df)
        working, harmonized = self._harmonize_zone_payloads(working, athlete_id=athlete_id)
        updated += harmonized
        self.storage.write_csv("activities_metrics.csv", working)
        return updated

    def harmonize_borders(self, athlete_id: Optional[str] = None) -> int:
        """Ensure a consistent border set/count for an athlete's activities."""
        metrics_df = self.storage.read_csv("activities_metrics.csv")
        if metrics_df.empty or "activityId" not in metrics_df.columns:
            return 0
        working = self._ensure_border_columns(metrics_df)
        working, updated = self._harmonize_zone_payloads(working, athlete_id=athlete_id)
        if updated > 0:
            self.storage.write_csv("activities_metrics.csv", working)
        return updated

    def build_weekly_zone_data(
        self,
        athlete_id: str,
        start_date: dt.date,
        end_date: dt.date,
        categories: Optional[Sequence[str]],
    ) -> pd.DataFrame:
        """Aggregate weekly time spent in each zone for selected activity filters."""
        activities_df = self._load_filtered_activities(
            athlete_id=athlete_id,
            start_date=start_date,
            end_date=end_date,
            categories=categories,
        )
        if activities_df.empty:
            return pd.DataFrame()

        rows: list[dict[str, object]] = []
        for row in activities_df.itertuples(index=False):
            activity_id = str(row.activityId)
            summary = self.load_zone_summary(activity_id)
            if summary is None or summary.empty:
                continue

            week_start = row.date - dt.timedelta(days=row.date.isoweekday() - 1)
            for summary_row in summary.itertuples(index=False):
                rows.append(
                    {
                        "weekStartDate": week_start,
                        "weekLabel": week_start.strftime("%Y-%m-%d"),
                        "zone": int(summary_row.zone),
                        "zone_label": f"Z{int(summary_row.zone)}",
                        "time_seconds": float(summary_row.time_seconds or 0.0),
                    }
                )

        if not rows:
            return pd.DataFrame()

        weekly_df = pd.DataFrame(rows)
        weekly_df = (
            weekly_df.groupby(["weekStartDate", "weekLabel", "zone", "zone_label"], as_index=False)[
                "time_seconds"
            ]
            .sum()
            .sort_values(["weekStartDate", "zone"])
            .reset_index(drop=True)
        )
        weekly_df["time_minutes"] = weekly_df["time_seconds"] / 60.0
        weekly_total = weekly_df.groupby("weekStartDate")["time_seconds"].transform("sum")
        weekly_df["pct_time"] = np.where(
            weekly_total > 0,
            (weekly_df["time_seconds"] / weekly_total) * 100.0,
            0.0,
        )
        return weekly_df

    def build_zone_speed_evolution(
        self,
        athlete_id: str,
        start_date: dt.date,
        end_date: dt.date,
        categories: Optional[Sequence[str]],
    ) -> pd.DataFrame:
        """Build weekly weighted mean speed and speed-eq by zone over time."""
        activities_df = self._load_filtered_activities(
            athlete_id=athlete_id,
            start_date=start_date,
            end_date=end_date,
            categories=categories,
        )
        if activities_df.empty:
            return pd.DataFrame()

        rows: list[dict[str, object]] = []
        for activity in activities_df.itertuples(index=False):
            activity_id = str(activity.activityId)
            summary = self.load_zone_summary(activity_id)
            if summary is None or summary.empty:
                continue

            week_start = activity.date - dt.timedelta(days=activity.date.isoweekday() - 1)
            for zone_row in summary.itertuples(index=False):
                time_seconds = float(zone_row.time_seconds or 0.0)
                if time_seconds <= 0:
                    continue
                avg_speed = pd.to_numeric(pd.Series([zone_row.avg_speed_kmh]), errors="coerce").iloc[0]
                avg_speedeq = pd.to_numeric(
                    pd.Series([zone_row.avg_speedeq_kmh]),
                    errors="coerce",
                ).iloc[0]
                speed_weight_seconds = time_seconds if pd.notna(avg_speed) else 0.0
                speedeq_weight_seconds = time_seconds if pd.notna(avg_speedeq) else 0.0
                rows.append(
                    {
                        "weekStartDate": week_start,
                        "weekLabel": week_start.strftime("%Y-%m-%d"),
                        "zone": int(zone_row.zone),
                        "zone_label": f"Z{int(zone_row.zone)}",
                        "time_seconds": time_seconds,
                        "speed_weight_seconds": speed_weight_seconds,
                        "speedeq_weight_seconds": speedeq_weight_seconds,
                        "speed_contrib": (float(avg_speed) * speed_weight_seconds)
                        if pd.notna(avg_speed)
                        else 0.0,
                        "speedeq_contrib": (float(avg_speedeq) * speedeq_weight_seconds)
                        if pd.notna(avg_speedeq)
                        else 0.0,
                    }
                )

        if not rows:
            return pd.DataFrame()

        grouped = (
            pd.DataFrame(rows)
            .groupby(["weekStartDate", "weekLabel", "zone", "zone_label"], as_index=False)
            .agg(
                time_seconds=("time_seconds", "sum"),
                speed_weight_seconds=("speed_weight_seconds", "sum"),
                speedeq_weight_seconds=("speedeq_weight_seconds", "sum"),
                speed_contrib=("speed_contrib", "sum"),
                speedeq_contrib=("speedeq_contrib", "sum"),
            )
            .sort_values(["weekStartDate", "zone"])
            .reset_index(drop=True)
        )

        grouped["avg_speed_kmh"] = np.where(
            grouped["speed_weight_seconds"] > 0,
            grouped["speed_contrib"] / grouped["speed_weight_seconds"],
            np.nan,
        )
        grouped["avg_speedeq_kmh"] = np.where(
            grouped["speedeq_weight_seconds"] > 0,
            grouped["speedeq_contrib"] / grouped["speedeq_weight_seconds"],
            np.nan,
        )
        grouped["date"] = pd.to_datetime(grouped["weekStartDate"], errors="coerce", format="mixed")
        return grouped

    def build_activity_zone_speed_points(
        self,
        athlete_id: str,
        start_date: dt.date,
        end_date: dt.date,
        categories: Optional[Sequence[str]],
    ) -> pd.DataFrame:
        activities_df = self._load_filtered_activities(
            athlete_id=athlete_id,
            start_date=start_date,
            end_date=end_date,
            categories=categories,
        )
        if activities_df.empty:
            return pd.DataFrame()

        rows: list[dict[str, object]] = []
        for activity in activities_df.itertuples(index=False):
            activity_id = str(activity.activityId)
            summary = self.load_zone_summary(activity_id)
            if summary is None or summary.empty:
                continue
            for zone_row in summary.itertuples(index=False):
                rows.append(
                    {
                        "activityId": activity_id,
                        "date": pd.to_datetime(activity.date, errors="coerce", format="mixed"),
                        "zone": int(zone_row.zone),
                        "zone_label": f"Z{int(zone_row.zone)}",
                        "time_seconds": float(zone_row.time_seconds or 0.0),
                        "avg_speed_kmh": pd.to_numeric(
                            pd.Series([zone_row.avg_speed_kmh]),
                            errors="coerce",
                        ).iloc[0],
                        "avg_speedeq_kmh": pd.to_numeric(
                            pd.Series([zone_row.avg_speedeq_kmh]),
                            errors="coerce",
                        ).iloc[0],
                    }
                )
        if not rows:
            return pd.DataFrame()
        points_df = pd.DataFrame(rows)
        points_df = points_df.dropna(subset=["date"]).sort_values(["date", "zone"]).reset_index(drop=True)
        return points_df

    def _load_filtered_activities(
        self,
        athlete_id: str,
        start_date: dt.date,
        end_date: dt.date,
        categories: Optional[Sequence[str]],
    ) -> pd.DataFrame:
        df = self.storage.read_csv("activities_metrics.csv")
        if df.empty:
            return pd.DataFrame()

        needed_cols = {"activityId", "athleteId", "startDate", "category"}
        if not needed_cols.issubset(set(df.columns)):
            return pd.DataFrame()

        filtered = df[df["athleteId"].astype(str) == str(athlete_id)].copy()
        filtered["date"] = pd.to_datetime(filtered["startDate"], errors="coerce", format="mixed").dt.date
        filtered = filtered.dropna(subset=["date"])
        filtered = filtered[
            (filtered["date"] >= start_date)
            & (filtered["date"] <= end_date)
        ]

        if categories:
            allowed = {str(c).upper() for c in categories}
            filtered["category"] = filtered["category"].astype(str).str.upper()
            filtered = filtered[filtered["category"].isin(allowed)]

        return filtered[["activityId", "date"]].drop_duplicates().reset_index(drop=True)

    def _compute_zones_with_metadata(
        self,
        activity_id: str,
        *,
        athlete_id: Optional[str] = None,
        activity_date: Optional[dt.date] = None,
        hr_speed_shift: Optional[object] = None,
    ) -> Optional[dict[str, object]]:
        ts_df = self._prepare_activity_timeseries(activity_id)
        if ts_df is None:
            return None
        working = ts_df.dropna(subset=["hr_smooth"]).copy()
        if working.empty:
            return None
        context_athlete_id = athlete_id
        context_activity_date = activity_date
        if context_athlete_id is None or context_activity_date is None:
            loaded_athlete_id, loaded_activity_date = self._load_activity_context(activity_id)
            context_athlete_id = context_athlete_id or loaded_athlete_id
            context_activity_date = context_activity_date or loaded_activity_date

        reference_hr = self._build_reference_hr_samples(
            activity_id=activity_id,
            fallback_hr=working["hr_smooth"],
            athlete_id=context_athlete_id,
            activity_date=context_activity_date,
        )
        fitted = self._fit_gmm_on_hr(reference_hr)
        if fitted is None:
            return None

        gmm, zones, sorted_means = fitted
        hr_values = working["hr_smooth"].to_numpy(dtype=float).reshape(-1, 1)
        components = gmm.predict(hr_values)
        working["cluster"] = components.astype(int)
        working["zone"] = pd.Series([zones[c] for c in components], index=working.index).astype(int)
        working["zone_label"] = working["zone"].map(lambda z: f"Z{z}")
        working = self._compute_durations(working)

        resolved_shift = (
            hr_speed_shift if hr_speed_shift is not None else self._load_hr_speed_shift(activity_id)
        )
        summary = self._build_zone_summary(working, hr_speed_shift=resolved_shift)
        sample_count = int(reference_hr.dropna().shape[0])
        fit_date = context_activity_date or dt.date.today()
        return {
            "zones_ts_df": working,
            "summary_df": summary,
            "borders": self._compute_zone_borders(sorted_means),
            "zone_count_used": int(len(sorted_means)),
            "sample_count": sample_count,
            "fit_date": fit_date,
        }

    def _prepare_activity_timeseries(self, activity_id: str) -> Optional[pd.DataFrame]:
        ts_df = self.ts_service.load(activity_id)
        if ts_df is None or ts_df.empty:
            return None
        if "timestamp" not in ts_df.columns or "hr" not in ts_df.columns:
            return None
        ts_df = ts_df.copy()
        ts_df["timestamp"] = pd.to_datetime(ts_df["timestamp"], errors="coerce", format="mixed")
        ts_df = _to_numeric(ts_df, ["hr", "paceKmh"])
        ts_df = ts_df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if ts_df.empty or ts_df["hr"].dropna().empty:
            return None
        ts_df["minutes"] = (ts_df["timestamp"] - ts_df["timestamp"].iloc[0]).dt.total_seconds() / 60.0
        ts_df["hr_smooth"] = ts_df["hr"].rolling(
            window=HR_SMOOTHING_WINDOW, min_periods=1, center=True
        ).mean()
        ts_df["speed_kmh"] = ts_df["paceKmh"] if "paceKmh" in ts_df.columns else np.nan
        self._attach_speedeq(activity_id, ts_df)
        return ts_df

    def _compute_durations(self, zones_df: pd.DataFrame) -> pd.DataFrame:
        working = zones_df.copy()
        working["duration_seconds"] = (
            working["timestamp"].diff().dt.total_seconds().clip(lower=0.0).fillna(0.0)
        )
        positive_durations = working.loc[working["duration_seconds"] > 0, "duration_seconds"]
        default_step = float(positive_durations.median()) if not positive_durations.empty else 1.0
        if not working.empty:
            working.iloc[0, working.columns.get_loc("duration_seconds")] = default_step
        return working

    def _load_activity_context(self, activity_id: str) -> tuple[Optional[str], Optional[dt.date]]:
        metrics_df = self.storage.read_csv("activities_metrics.csv")
        if metrics_df.empty:
            return None, None
        if "activityId" not in metrics_df.columns:
            return None, None

        match = metrics_df[metrics_df["activityId"].astype(str) == str(activity_id)]
        if match.empty:
            return None, None

        athlete_id = str(match.iloc[0].get("athleteId") or "").strip() or None
        activity_date = pd.to_datetime(match.iloc[0].get("startDate"), errors="coerce", format="mixed")
        return athlete_id, (activity_date.date() if pd.notna(activity_date) else None)

    def _build_reference_hr_samples(
        self,
        *,
        activity_id: str,
        fallback_hr: pd.Series,
        athlete_id: Optional[str],
        activity_date: Optional[dt.date],
    ) -> pd.Series:
        if not athlete_id or activity_date is None:
            return fallback_hr.dropna()

        window_start = activity_date - dt.timedelta(days=self.window_days)
        activities_df = self.storage.read_csv("activities_metrics.csv")
        if activities_df.empty:
            return fallback_hr.dropna()
        required_cols = {"activityId", "athleteId", "startDate"}
        if not required_cols.issubset(set(activities_df.columns)):
            return fallback_hr.dropna()

        activities_df = activities_df[activities_df["athleteId"].astype(str) == str(athlete_id)].copy()
        activities_df["date"] = pd.to_datetime(activities_df["startDate"], errors="coerce", format="mixed").dt.date
        activities_df = activities_df.dropna(subset=["date"])
        activities_df = activities_df[
            (activities_df["date"] >= window_start) & (activities_df["date"] <= activity_date)
        ]
        if self.fit_activity_types and "category" in activities_df.columns:
            allowed = {str(cat).upper() for cat in self.fit_activity_types}
            activities_df["category"] = activities_df["category"].astype(str).str.upper()
            activities_df = activities_df[activities_df["category"].isin(allowed)]
        if activities_df.empty:
            return fallback_hr.dropna()

        hr_samples: list[pd.Series] = []
        for aid in activities_df["activityId"].astype(str).drop_duplicates().tolist():
            series = self._load_activity_hr_smooth(aid)
            if not series.empty:
                hr_samples.append(series)

        if not hr_samples:
            return fallback_hr.dropna()

        monthly_hr = pd.concat(hr_samples, ignore_index=True).dropna()
        if monthly_hr.empty:
            return fallback_hr.dropna()

        # Ensure current activity contributes to fitting if missing from activities_metrics.
        if str(activity_id) not in activities_df["activityId"].astype(str).tolist():
            monthly_hr = pd.concat([monthly_hr, fallback_hr.dropna()], ignore_index=True)
        return monthly_hr

    def _load_activity_hr_smooth(self, activity_id: str) -> pd.Series:
        metrics_df = self.ts_service.load_metrics_ts(activity_id)
        if metrics_df is not None and not metrics_df.empty:
            if "hr_smooth" in metrics_df.columns:
                hr_smooth = pd.to_numeric(metrics_df["hr_smooth"], errors="coerce").dropna()
                if not hr_smooth.empty:
                    return hr_smooth
            if "hr" in metrics_df.columns:
                hr_values = pd.to_numeric(metrics_df["hr"], errors="coerce")
                hr_smooth = hr_values.rolling(
                    window=HR_SMOOTHING_WINDOW,
                    min_periods=1,
                    center=True,
                ).mean()
                hr_smooth = hr_smooth.dropna()
                if not hr_smooth.empty:
                    return hr_smooth

        raw_df = self.ts_service.load(activity_id)
        if raw_df is None or raw_df.empty or "hr" not in raw_df.columns:
            return pd.Series(dtype=float)
        hr_values = pd.to_numeric(raw_df["hr"], errors="coerce")
        hr_smooth = hr_values.rolling(window=HR_SMOOTHING_WINDOW, min_periods=1, center=True).mean()
        return hr_smooth.dropna()

    def _fit_gmm_on_hr(
        self,
        hr_series: pd.Series,
    ) -> Optional[tuple[_Weighted1DGMM, dict[int, int], np.ndarray]]:
        values = hr_series.dropna().to_numpy(dtype=np.float64)
        if values.size < 6:
            return None

        if values.min() >= 0.0 and values.max() <= 300.0:
            hist = _hr_to_hist(values)
            nz = np.flatnonzero(hist)
            vals = _HIST_CENTERS[nz]
            weights = hist[nz]
        else:
            vals, weights = np.unique(np.round(values, 1), return_counts=True)

        unique_count = int(vals.size)
        max_components = min(self.zone_count, int(values.size), unique_count)
        if max_components < 2:
            return None

        for n_components in range(max_components, 1, -1):
            try:
                fitted = _fit_1d_gmm_weighted(vals, weights, n_components)
                if fitted is not None:
                    return fitted
            except Exception:
                continue
        return None

    def backfill_borders_fast(
        self,
        metrics_df: pd.DataFrame,
        *,
        hr_smooth_by_id: Dict[str, np.ndarray],
        activity_ts_by_id: Optional[Dict[str, pd.DataFrame]] = None,
        athlete_id: Optional[str] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """O(N) sliding-window 90-day histogram + vectorized 1D weighted EM backfill.

        Returns (updated_metrics_df, combined_hr_zones_df) with zero per-activity CSV I/O.
        """
        if metrics_df.empty or "activityId" not in metrics_df.columns:
            return metrics_df, pd.DataFrame()

        working = self._ensure_border_columns(metrics_df.copy())
        if athlete_id:
            target_mask = working["athleteId"].astype(str) == str(athlete_id)
        else:
            target_mask = pd.Series(True, index=working.index)

        allowed_types = set(self.fit_activity_types) if self.fit_activity_types else set()
        hist_cache: Dict[str, np.ndarray] = {
            aid: _hr_to_hist(arr) for aid, arr in hr_smooth_by_id.items() if arr.size > 0
        }

        summary_frames: list[pd.DataFrame] = []
        target_athletes = (
            [str(athlete_id)]
            if athlete_id
            else working.loc[target_mask, "athleteId"].dropna().astype(str).unique().tolist()
        )

        for ath in target_athletes:
            ath_mask = working["athleteId"].astype(str) == ath
            sub = working.loc[ath_mask].copy()
            if sub.empty:
                continue
            sub["_sort_date"] = pd.to_datetime(sub.get("startDate"), errors="coerce", format="mixed")
            sub = sub.sort_values(["_sort_date", "activityId"])

            # Precompute O(1) sliding 90-day histogram across chronologically sorted activities
            window_deque: deque[tuple[dt.date, str]] = deque()
            window_hist = np.zeros(_HIST_BINS, dtype=np.int64)
            seen_in_window: set[str] = set()

            for idx, row in sub.iterrows():
                aid = str(row.get("activityId") or "").strip()
                if not aid:
                    continue
                act_dt = row["_sort_date"]
                act_date = act_dt.date() if pd.notna(act_dt) else None
                cat = str(row.get("category") or "").strip().upper()
                eligible = (not allowed_types) or (cat in allowed_types)

                if act_date is not None:
                    cutoff = act_date - dt.timedelta(days=self.window_days)
                    while window_deque and window_deque[0][0] < cutoff:
                        _, old_aid = window_deque.popleft()
                        seen_in_window.discard(old_aid)
                        old_h = hist_cache.get(old_aid)
                        if old_h is not None:
                            window_hist -= old_h
                    if eligible and aid not in seen_in_window and aid in hist_cache:
                        window_deque.append((act_date, aid))
                        seen_in_window.add(aid)
                        window_hist += hist_cache[aid]

                act_hist = hist_cache.get(aid)
                if act_hist is None or int(act_hist.sum()) < 6:
                    continue

                # Ensure current activity contributes even if not in allowed_types
                if act_date is not None and int(window_hist.sum()) >= 6:
                    fit_hist = window_hist if aid in seen_in_window else (window_hist + act_hist)
                else:
                    fit_hist = act_hist

                nz = np.flatnonzero(fit_hist)
                vals = _HIST_CENTERS[nz]
                weights = fit_hist[nz]
                sample_count = int(weights.sum())
                max_k = min(self.zone_count, sample_count, int(vals.size))
                if max_k < 2:
                    continue

                fitted = None
                for k in range(max_k, 1, -1):
                    fitted = _fit_1d_gmm_weighted(vals, weights, k)
                    if fitted is not None:
                        break
                if fitted is None:
                    continue

                gmm, zone_map, sorted_means = fitted
                borders = self._compute_zone_borders(sorted_means)
                payload = self._build_borders_payload(
                    borders=borders,
                    zone_count_used=int(sorted_means.size),
                    sample_count=sample_count,
                    fit_date=act_date or dt.date.today(),
                )
                for key, val in payload.items():
                    working.at[idx, key] = val

                # Build per-activity zone summary directly in memory if timeseries available
                if activity_ts_by_id is not None and aid in activity_ts_by_id:
                    ts_ready = activity_ts_by_id[aid]
                    if not ts_ready.empty and "hr_smooth" in ts_ready.columns:
                        hr_vals = ts_ready["hr_smooth"].to_numpy(dtype=np.float64)
                        valid_hr = np.isfinite(hr_vals)
                        if valid_hr.any():
                            w_df = ts_ready.loc[valid_hr].copy()
                            comps = gmm.predict(hr_vals[valid_hr])
                            w_df["cluster"] = comps.astype(int)
                            w_df["zone"] = np.array([zone_map[int(c)] for c in comps], dtype=int)
                            w_df["zone_label"] = [f"Z{z}" for z in w_df["zone"]]
                            summary = self._build_zone_summary(w_df, hr_speed_shift=row.get("hrSpeedShift"))
                            summary.insert(0, "activityId", aid)
                            summary_frames.append(summary)

        working, _ = self._harmonize_zone_payloads(working, athlete_id=athlete_id)
        combined_zones = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
        return working, combined_zones

    def _attach_speedeq(self, activity_id: str, ts_df: pd.DataFrame) -> None:
        if "speed_kmh" in ts_df.columns:
            speed_fallback = pd.to_numeric(ts_df["speed_kmh"], errors="coerce")
        else:
            speed_fallback = pd.Series(np.nan, index=ts_df.index)

        metrics_df = self.ts_service.load_metrics_ts(activity_id)

        if metrics_df is None or metrics_df.empty or "speedeq_smooth" not in metrics_df.columns:
            ts_df["speedeq_smooth"] = speed_fallback
            return

        speedeq = pd.to_numeric(metrics_df["speedeq_smooth"], errors="coerce").reset_index(drop=True)
        ts_df["speedeq_smooth"] = speed_fallback
        min_len = min(len(ts_df), len(speedeq))
        if min_len > 0:
            fallback_slice = speed_fallback.iloc[:min_len].reset_index(drop=True)
            speedeq_slice = speedeq.iloc[:min_len]
            ts_df.loc[: min_len - 1, "speedeq_smooth"] = (
                speedeq_slice.where(speedeq_slice.notna(), fallback_slice).to_numpy()
            )

    def _build_zone_summary(self, zones_df: pd.DataFrame, hr_speed_shift: Optional[object]) -> pd.DataFrame:
        working = zones_df.copy()
        shift_steps = _to_int(hr_speed_shift, 0)
        if "speed_kmh" in working.columns:
            speed_aligned = pd.to_numeric(working["speed_kmh"], errors="coerce")
        else:
            speed_aligned = pd.Series(np.nan, index=working.index, dtype="float64")
        if "speedeq_smooth" in working.columns:
            speedeq_aligned = pd.to_numeric(working["speedeq_smooth"], errors="coerce")
        else:
            speedeq_aligned = pd.Series(np.nan, index=working.index, dtype="float64")
        if shift_steps != 0:
            speed_aligned = speed_aligned.shift(-shift_steps)
            speedeq_aligned = speedeq_aligned.shift(-shift_steps)
        working["speed_aligned_kmh"] = speed_aligned
        working["speedeq_aligned_kmh"] = speedeq_aligned

        grouped = (
            working.groupby("zone", as_index=False)
            .agg(
                hr_mean=("hr_smooth", "mean"),
                hr_min=("hr_smooth", "min"),
                hr_max=("hr_smooth", "max"),
                time_seconds=("duration_seconds", "sum"),
                avg_speed_kmh=("speed_aligned_kmh", "mean"),
                avg_speedeq_kmh=("speedeq_aligned_kmh", "mean"),
            )
            .sort_values("zone")
        )
        grouped = self._ensure_all_zones(grouped)
        total = float(grouped["time_seconds"].sum())
        grouped["pct_time"] = np.where(
            total > 0,
            grouped["time_seconds"] / total * 100.0,
            0.0,
        )
        grouped["zone"] = grouped["zone"].astype(int)
        grouped["zone_label"] = grouped["zone"].map(lambda z: f"Z{int(z)}")
        return grouped[
            [
                "zone",
                "zone_label",
                "hr_mean",
                "hr_min",
                "hr_max",
                "time_seconds",
                "avg_speed_kmh",
                "avg_speedeq_kmh",
                "pct_time",
            ]
        ].sort_values("zone")

    def _ensure_all_zones(self, summary_df: pd.DataFrame) -> pd.DataFrame:
        base = pd.DataFrame({"zone": list(range(1, self.zone_count + 1))})
        summary_df = summary_df.copy()
        merged = base.merge(summary_df, on="zone", how="left")
        merged["time_seconds"] = pd.to_numeric(merged.get("time_seconds"), errors="coerce").fillna(0.0)
        for col in ("hr_mean", "hr_min", "hr_max", "avg_speed_kmh", "avg_speedeq_kmh", "pct_time"):
            if col in merged.columns:
                merged[col] = pd.to_numeric(merged[col], errors="coerce")
            else:
                merged[col] = np.nan
        if "zone_label" not in merged.columns:
            merged["zone_label"] = merged["zone"].map(lambda z: f"Z{int(z)}")
        else:
            merged["zone_label"] = merged["zone"].map(lambda z: f"Z{int(z)}")
        return merged.sort_values("zone").reset_index(drop=True)

    def _load_hr_speed_shift(self, activity_id: str) -> int:
        metrics_df = self.storage.read_csv("activities_metrics.csv")
        if metrics_df.empty or "activityId" not in metrics_df.columns:
            return 0
        match = metrics_df[metrics_df["activityId"].astype(str) == str(activity_id)]
        if match.empty:
            return 0
        return _to_int(match.iloc[0].get("hrSpeedShift"), 0)

    def _compute_zone_borders(self, sorted_means: np.ndarray) -> list[float]:
        if sorted_means.size < 2:
            return []
        return [
            float((sorted_means[idx] + sorted_means[idx + 1]) / 2.0)
            for idx in range(sorted_means.size - 1)
        ]

    def _build_borders_payload(
        self,
        *,
        borders: list[float],
        zone_count_used: int,
        sample_count: int,
        fit_date: dt.date,
    ) -> dict[str, object]:
        payload: dict[str, object] = {col: np.nan for col in BORDER_COLUMNS}
        for idx, border in enumerate(borders[:MAX_PERSISTED_BORDERS], start=1):
            payload[f"hrZone_z{idx}_upper"] = float(border)
        payload["hrZone_gmm_sample_count"] = int(sample_count)
        payload["hrZone_gmm_fit_date"] = str(fit_date)
        payload["hrZone_zone_count"] = int(max(2, min(zone_count_used, MAX_PERSISTED_BORDERS + 1)))
        return payload

    def _assign_zones_from_borders(self, hr_series: pd.Series, borders: Sequence[float]) -> pd.Series:
        if not borders:
            return pd.Series(np.nan, index=hr_series.index, dtype="float64")
        bins = [-np.inf, *list(borders), np.inf]
        bucket = pd.cut(hr_series, bins=bins, labels=False, include_lowest=True)
        return pd.to_numeric(bucket, errors="coerce") + 1

    def _ensure_border_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in [*BORDER_COLUMNS, *ZONE_METADATA_COLUMNS]:
            if col not in out.columns:
                out[col] = pd.Series(dtype="object")
        return out

    def _backfill_target_rows(
        self,
        working: pd.DataFrame,
        target_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, int]:
        updated = 0
        for idx, row in target_df.iterrows():
            activity_id = str(row.get("activityId") or "").strip()
            if not activity_id:
                continue
            row_athlete_id = str(row.get("athleteId") or "").strip() or None
            row_date = pd.to_datetime(row.get("startDate"), errors="coerce", format="mixed")
            payload = self.compute_and_store_borders(
                activity_id,
                athlete_id=row_athlete_id,
                activity_date=row_date.date() if pd.notna(row_date) else None,
                hr_speed_shift=row.get("hrSpeedShift"),
            )
            if payload is None:
                continue
            for key, value in payload.items():
                working.at[idx, key] = value
            updated += 1
        return working, updated

    def _find_last_zone_date(self, athlete_id: str, before_date: dt.date) -> Optional[dt.date]:
        metrics_df = self.storage.read_csv("activities_metrics.csv")
        if (
            metrics_df.empty
            or "athleteId" not in metrics_df.columns
            or "startDate" not in metrics_df.columns
            or "hrZone_z1_upper" not in metrics_df.columns
        ):
            return None
        working = metrics_df[metrics_df["athleteId"].astype(str) == str(athlete_id)].copy()
        if working.empty:
            return None
        working["date"] = pd.to_datetime(working["startDate"], errors="coerce", format="mixed").dt.date
        working["z1"] = pd.to_numeric(working["hrZone_z1_upper"], errors="coerce")
        working = working[
            working["date"].notna() & working["z1"].notna() & (working["date"] < before_date)
        ]
        if working.empty:
            return None
        return working["date"].max()

    def _harmonize_zone_payloads(
        self,
        working: pd.DataFrame,
        *,
        athlete_id: Optional[str] = None,
    ) -> tuple[pd.DataFrame, int]:
        if working.empty or "activityId" not in working.columns:
            return working, 0
        if "athleteId" not in working.columns:
            return working, 0

        out = self._ensure_border_columns(working)
        updated = 0
        if athlete_id:
            athlete_ids = [str(athlete_id)]
        else:
            athlete_ids = (
                out["athleteId"]
                .dropna()
                .astype(str)
                .map(str.strip)
                .replace("", np.nan)
                .dropna()
                .drop_duplicates()
                .tolist()
            )

        for current_athlete in athlete_ids:
            mask = out["athleteId"].astype(str) == str(current_athlete)
            subset = out.loc[mask].copy()
            if subset.empty:
                continue

            subset["sort_date"] = pd.to_datetime(subset.get("startDate"), errors="coerce", format="mixed")
            subset = subset.sort_values(["sort_date", "activityId"])
            ordered_indices = subset.index.tolist()
            if not ordered_indices:
                continue

            parsed_by_index: dict[int, Optional[tuple[int, list[float]]]] = {}
            for idx in ordered_indices:
                parsed_by_index[idx] = self._parse_row_zone_payload(subset.loc[idx])

            valid_payloads = [
                payload for payload in parsed_by_index.values() if payload is not None
            ]
            if not valid_payloads:
                continue

            target_border_count = max(border_count for border_count, _ in valid_payloads)
            if target_border_count <= 0:
                continue
            target_zone_count = target_border_count + 1

            references: dict[int, list[float]] = {}
            for idx in ordered_indices:
                payload = parsed_by_index.get(idx)
                if payload is None:
                    continue
                border_count, borders = payload
                if border_count == target_border_count:
                    references[idx] = borders
            if not references:
                continue

            previous_ref: dict[int, Optional[list[float]]] = {}
            next_ref: dict[int, Optional[list[float]]] = {}
            last_borders: Optional[list[float]] = None
            for idx in ordered_indices:
                if idx in references:
                    last_borders = references[idx]
                previous_ref[idx] = last_borders
            last_borders = None
            for idx in reversed(ordered_indices):
                if idx in references:
                    last_borders = references[idx]
                next_ref[idx] = last_borders

            for idx in ordered_indices:
                payload = parsed_by_index.get(idx)
                if payload is not None and payload[0] == target_border_count:
                    canonical_borders = payload[1]
                else:
                    canonical_borders = previous_ref.get(idx) or next_ref.get(idx)
                if canonical_borders is None:
                    continue
                if self._apply_row_zone_payload(
                    out,
                    idx,
                    borders=canonical_borders,
                    zone_count=target_zone_count,
                ):
                    updated += 1

        return out, updated

    @staticmethod
    def _fast_float(value: object) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, (int, float, np.number)):
            f = float(value)
            return None if (f != f) else f  # NaN check without pandas overhead
        s = str(value).strip()
        if not s:
            return None
        try:
            f = float(s)
            return None if (f != f) else f
        except ValueError:
            return None

    @classmethod
    def _parse_row_zone_payload(cls, row: pd.Series) -> Optional[tuple[int, list[float]]]:
        raw_zone_count = cls._fast_float(row.get("hrZone_zone_count"))
        if raw_zone_count is not None:
            zone_count = max(2, min(int(raw_zone_count), MAX_PERSISTED_BORDERS + 1))
            expected_borders = min(zone_count - 1, MAX_PERSISTED_BORDERS)
            borders: list[float] = []
            for idx in range(1, expected_borders + 1):
                parsed = cls._fast_float(row.get(f"hrZone_z{idx}_upper"))
                if parsed is None:
                    return None
                borders.append(parsed)
            if any(borders[i] >= borders[i + 1] for i in range(len(borders) - 1)):
                return None
            return expected_borders, borders

        borders = []
        for idx in range(1, MAX_PERSISTED_BORDERS + 1):
            parsed = cls._fast_float(row.get(f"hrZone_z{idx}_upper"))
            if parsed is None:
                break
            borders.append(parsed)
        if not borders:
            return None
        if any(borders[i] >= borders[i + 1] for i in range(len(borders) - 1)):
            return None
        return len(borders), borders

    @classmethod
    def _same_numeric(cls, old_value: object, new_value: object) -> bool:
        old_num = cls._fast_float(old_value)
        new_num = cls._fast_float(new_value)
        if old_num is None and new_num is None:
            return True
        if old_num is None or new_num is None:
            return False
        return abs(old_num - new_num) <= (1e-8 + 1e-5 * abs(new_num))

    def _apply_row_zone_payload(
        self,
        df: pd.DataFrame,
        idx: int,
        *,
        borders: Sequence[float],
        zone_count: int,
    ) -> bool:
        changed = False
        for border_idx, col in enumerate(BORDER_COLUMNS, start=1):
            new_value: object = np.nan
            if border_idx <= len(borders):
                new_value = float(borders[border_idx - 1])
            old_value = df.at[idx, col] if col in df.columns else np.nan
            if not self._same_numeric(old_value, new_value):
                df.at[idx, col] = new_value
                changed = True

        old_zone_count = self._fast_float(df.at[idx, "hrZone_zone_count"])
        if old_zone_count is None or int(old_zone_count) != int(zone_count):
            df.at[idx, "hrZone_zone_count"] = int(zone_count)
            changed = True
        return changed
