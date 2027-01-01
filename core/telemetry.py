"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Action Logging & Usage Telemetry engine for RunningManager.

Records every user action, page visit, lazy tab switch, navigation jump,
module toggle, EventBus dispatch, and runtime error to two local sinks:
  1. Embedded DuckDB table `telemetry_events` (fast SQL analytics & UI viewer)
  2. Rotating JSONL file `data/logs/actions.jsonl` (0600) + Python `logging`

Strict privacy invariant:
  - Automatically strips/redacts sensitive keys (passwords, tokens, MFA codes,
    emails, cookies, secrets) before persisting or logging.
  - Telemetry failures NEVER break or slow down user actions.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd

from core.storage.duckdb_store import DuckDBStore

LOGGER = logging.getLogger("running_manager.telemetry")

_SENSITIVE_KEY_RE = re.compile(
    r"(pass(word|phrase)?|secret|token|api[_-]?key|fernet|mfa|otp|code|email|mail|auth|cookie|cred|bearer|private)",
    re.IGNORECASE,
)
_MAX_STR_LEN = 160
_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB rotation threshold
_LOG_BACKUP_COUNT = 3
_FLAG_ENABLED = "telemetry_enabled"


@dataclass(frozen=True)
class FeatureSpec:
    """Canonical feature descriptor used to compare used vs unused functionality."""

    feature: str
    module_id: str
    label: str
    kind: str  # "page" | "tab" | "action"


# Exhaustive catalog of user-facing pages, tabs, and actions across core & modules.
# Used by the Telemetry UI to highlight what IS used and what is NEVER used.
FEATURE_CATALOG: Tuple[FeatureSpec, ...] = (
    # Core pages & actions
    FeatureSpec("page.home", "core", "Page Accueil", "page"),
    FeatureSpec("page.athlete", "core", "Page Athlète & Seuils", "page"),
    FeatureSpec("page.settings", "core", "Page Settings", "page"),
    FeatureSpec("home.quick_nav", "core", "Accès rapide Accueil", "action"),
    FeatureSpec("nav.mobile", "core", "Barre navigation mobile", "action"),
    FeatureSpec("nav.back", "core", "Bouton retour", "action"),
    FeatureSpec("athlete.select", "core", "Sélection d'athlète", "action"),
    FeatureSpec("athlete.create", "core", "Créer un athlète", "action"),
    FeatureSpec("athlete.update", "core", "Modifier profil athlète", "action"),
    FeatureSpec("athlete.save_thresholds", "core", "Sauvegarder les seuils", "action"),
    FeatureSpec("athlete.add_threshold", "core", "Ajouter un seuil", "action"),
    FeatureSpec("settings.module_toggle", "core", "Activer/désactiver un module", "action"),
    FeatureSpec("settings.module_preset", "core", "Preset de modules", "action"),
    FeatureSpec("settings.save_coach", "core", "Enregistrer réglages Coach", "action"),
    FeatureSpec("sports.filter_change", "core", "Modifier filtre des sports", "action"),
    FeatureSpec("settings.recompute_missing", "core", "Recalculer métriques manquantes", "action"),
    FeatureSpec("settings.recompute_all", "core", "Tout recalculer", "action"),
    FeatureSpec("settings.compact_parquet", "core", "Compacter Parquet ZSTD", "action"),
    FeatureSpec("settings.export_csv", "core", "Exporter CSV portable", "action"),
    FeatureSpec("settings.telemetry_export", "core", "Exporter logs télémétrie", "action"),
    FeatureSpec("settings.telemetry_purge", "core", "Purger logs télémétrie", "action"),
    # Activities
    FeatureSpec("page.activities", "activities", "Flux d'activités", "page"),
    FeatureSpec("page.activity_detail", "activities", "Fiche détail activité", "page"),
    FeatureSpec("activities.filter_reset", "activities", "Réinitialiser filtres activités", "action"),
    FeatureSpec("activities.open_detail", "activities", "Ouvrir une activité", "action"),
    FeatureSpec("activities.load_more", "activities", "Charger plus d'activités", "action"),
    FeatureSpec("activity.edit_metadata", "activities", "Modifier titre & description", "action"),
    FeatureSpec("activity.accept_proposal", "activities", "Accepter modif distante", "action"),
    FeatureSpec("activity.dismiss_proposal", "activities", "Refuser modif distante", "action"),
    FeatureSpec("activity.recompute_metrics", "activities", "Recalculer une activité", "action"),
    FeatureSpec("activity.export_gpx", "activities", "Exporter GPX", "action"),
    FeatureSpec("tab.activity.detail.tabs.overview", "activities", "Onglet Séries & Carte", "tab"),
    FeatureSpec("tab.activity.detail.tabs.laps", "activities", "Onglet Tours", "tab"),
    # Dashboard
    FeatureSpec("page.dashboard", "dashboard", "Dashboard charge & forme", "page"),
    FeatureSpec("dashboard.window_change", "dashboard", "Changer fenêtre Dashboard", "action"),
    FeatureSpec("dashboard.metric_change", "dashboard", "Changer métrique Dashboard", "action"),
    FeatureSpec("tab.dashboard.tabs.load", "dashboard", "Onglet Charge & Forme", "tab"),
    # Analytics
    FeatureSpec("page.analytics", "analytics", "Page Analytics", "page"),
    FeatureSpec("analytics.granularity_change", "analytics", "Changer agrégation Analytics", "action"),
    # HR Zones
    FeatureSpec("tab.activity.detail.tabs.hr_zones", "hr_zones", "Zones FC activité", "tab"),
    FeatureSpec("tab.dashboard.tabs.hr_zones", "hr_zones", "Évolution seuils FC (Dashboard)", "tab"),
    # Speed Profile
    FeatureSpec("tab.activity.detail.tabs.speed_profile", "speed_profile", "Profil vitesse activité", "tab"),
    FeatureSpec("tab.dashboard.tabs.speed_profile", "speed_profile", "Profil vitesse & %HRR (Dashboard)", "tab"),
    # Climbs & Descents
    FeatureSpec("page.climbs", "climbs", "Montées, Descentes & Classement", "page"),
    FeatureSpec("tab.activity.detail.tabs.climbs", "climbs", "Onglet Montées & Descentes activité", "tab"),
    FeatureSpec("climbs.exclude_toggle", "climbs", "Exclure/Restaurer segment du classement", "action"),
    FeatureSpec("climbs.recompute", "climbs", "Recalculer montées/descentes", "action"),
    # Similar Activities & Progression
    FeatureSpec("page.similar_activities", "similar_activities", "Activités similaires & Progression", "page"),
    FeatureSpec(
        "tab.activity.detail.tabs.similar_activities",
        "similar_activities",
        "Onglet Activités similaires",
        "tab",
    ),
    FeatureSpec("similar.mode_change", "similar_activities", "Changer mode similarité", "action"),
    FeatureSpec("similar.recompute_fingerprints", "similar_activities", "Recalculer empreintes GPS", "action"),
    # Planner
    FeatureSpec("page.planner", "planner", "Page Planner hebdomadaire", "page"),
    FeatureSpec("page.session_detail", "planner", "Détail séance planifiée", "page"),
    FeatureSpec("page.session_creator", "planner", "Créateur modèles de séances", "page"),
    FeatureSpec("planner.week_nav", "planner", "Navigation semaine Planner", "action"),
    FeatureSpec("planner.save_session", "planner", "Enregistrer séance planifiée", "action"),
    FeatureSpec("planner.delete_session", "planner", "Supprimer séance planifiée", "action"),
    FeatureSpec("planner.cancel_edit", "planner", "Annuler édition séance", "action"),
    FeatureSpec("planner.insert_template", "planner", "Insérer modèle de séance", "action"),
    FeatureSpec("planner.save_week_template", "planner", "Sauvegarder modèle de semaine", "action"),
    FeatureSpec("planner.apply_week_template", "planner", "Appliquer modèle de semaine", "action"),
    FeatureSpec("planner.create_template", "planner", "Créer modèle de séance", "action"),
    FeatureSpec("planner.edit_session_jump", "planner", "Éditer séance depuis détail", "action"),
    FeatureSpec("planner.link_activity", "planner", "Associer séance à activité", "action"),
    FeatureSpec("tab.activity.detail.tabs.planner", "planner", "Onglet Intervalles Prévu/Réalisé", "tab"),
    # Race Pacing
    FeatureSpec("page.race_pacing", "race_pacing", "Page Race Pacing", "page"),
    FeatureSpec("race_pacing.load_race", "race_pacing", "Charger une course", "action"),
    FeatureSpec("race_pacing.segment_gpx", "race_pacing", "Segmenter un GPX", "action"),
    FeatureSpec("race_pacing.apply_aid_stations", "race_pacing", "Appliquer ravitaillements", "action"),
    FeatureSpec("race_pacing.save_race", "race_pacing", "Enregistrer une course", "action"),
    FeatureSpec("race_pacing.replan_activity", "race_pacing", "Replanifier depuis une activité", "action"),
    FeatureSpec("race_pacing.link_pacing", "race_pacing", "Lier un plan de course", "action"),
    FeatureSpec("race_pacing.unlink_pacing", "race_pacing", "Délier un plan de course", "action"),
    FeatureSpec("tab.activity.detail.tabs.race_pacing", "race_pacing", "Onglet Comparaison Pacing", "tab"),
    # Integrations — Garmin
    FeatureSpec("garmin.connect", "integrations_garmin", "Connexion Garmin Connect", "action"),
    FeatureSpec("garmin.mfa_verify", "integrations_garmin", "Validation MFA Garmin", "action"),
    FeatureSpec("garmin.mfa_cancel", "integrations_garmin", "Annulation MFA Garmin", "action"),
    FeatureSpec("garmin.sync", "integrations_garmin", "Synchronisation API Garmin", "action"),
    FeatureSpec("garmin.disconnect", "integrations_garmin", "Déconnexion Garmin", "action"),
    FeatureSpec("garmin.accept_proposal", "integrations_garmin", "Appliquer modif Garmin (Settings)", "action"),
    FeatureSpec("garmin.dismiss_proposal", "integrations_garmin", "Ignorer modif Garmin (Settings)", "action"),
    FeatureSpec("garmin.import_archive", "integrations_garmin", "Import archive ZIP Garmin", "action"),
    # Integrations — Strava
    FeatureSpec("strava.oauth_callback", "integrations_strava", "Callback OAuth Strava", "action"),
    FeatureSpec("strava.sync", "integrations_strava", "Synchronisation API Strava", "action"),
    FeatureSpec("strava.rebuild_cache", "integrations_strava", "Reconstruire cache Strava", "action"),
    FeatureSpec("strava.disconnect", "integrations_strava", "Déconnexion Strava", "action"),
    FeatureSpec("strava.import_archive", "integrations_strava", "Import archive GDPR Strava", "action"),
)


def _sanitize_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, dict):
        return sanitize_metadata(val)
    if isinstance(val, (list, tuple, set)):
        return [_sanitize_value(v) for v in list(val)[:20]]
    text = str(val)
    if len(text) > _MAX_STR_LEN:
        text = text[: _MAX_STR_LEN - 1] + "…"
    return text


def sanitize_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively redact sensitive keys and cap string lengths for safe logging."""
    if not metadata:
        return {}
    clean: Dict[str, Any] = {}
    for raw_k, raw_v in metadata.items():
        key = str(raw_k)
        if _SENSITIVE_KEY_RE.search(key):
            clean[key] = "[REDACTED]"
        else:
            clean[key] = _sanitize_value(raw_v)
    return clean


def _get_streamlit_session_state() -> Optional[Any]:
    try:
        import streamlit as st

        return st.session_state
    except Exception:
        return None


def _current_session_id(fallback: str) -> str:
    state = _get_streamlit_session_state()
    if state is None:
        return fallback
    try:
        sid = state.get("_telemetry_session_id")
        if not sid:
            sid = uuid.uuid4().hex[:12]
            state["_telemetry_session_id"] = sid
        return str(sid)
    except Exception:
        return fallback


def _current_athlete_id() -> str:
    state = _get_streamlit_session_state()
    if state is None:
        return ""
    try:
        return str(state.get("selected_athlete_id") or "")
    except Exception:
        return ""


class TelemetryService:
    """Thread-safe, fail-safe action logger & telemetry aggregator."""

    def __init__(self, store: DuckDBStore, *, log_dir: Optional[Path] = None) -> None:
        self.store = store
        self.log_dir = Path(log_dir) if log_dir else (store.base_dir / "logs")
        self.log_path = self.log_dir / "actions.jsonl"
        self._file_lock = threading.Lock()
        self._fallback_session_id = f"proc-{uuid.uuid4().hex[:8]}"

    @property
    def enabled(self) -> bool:
        try:
            raw = self.store.get_app_flag(_FLAG_ENABLED, default="true")
            return raw.strip().lower() not in {"false", "0", "off", "no"}
        except Exception:
            return True

    def set_enabled(self, enabled: bool) -> None:
        self.store.set_app_flag(_FLAG_ENABLED, "true" if enabled else "false")

    def _rotate_if_needed(self) -> None:
        try:
            if not self.log_path.exists() or self.log_path.stat().st_size < _LOG_MAX_BYTES:
                return
            for idx in range(_LOG_BACKUP_COUNT - 1, 0, -1):
                src = self.log_dir / f"actions.{idx}.jsonl"
                dst = self.log_dir / f"actions.{idx + 1}.jsonl"
                if src.exists():
                    src.replace(dst)
            self.log_path.replace(self.log_dir / "actions.1.jsonl")
        except Exception:
            pass

    def _append_jsonl(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self._file_lock:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._rotate_if_needed()
            existed = self.log_path.exists()
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if not existed:
                try:
                    os.chmod(self.log_path, 0o600)
                except OSError:
                    pass

    def track(
        self,
        feature: str,
        action: str = "click",
        *,
        category: str = "action",
        module_id: str = "core",
        status: str = "ok",
        duration_ms: Optional[float] = None,
        athlete_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        force: bool = False,
    ) -> Optional[str]:
        """Record a single telemetry event to DuckDB, JSONL, and Python logging.

        Fail-safe: never raises so user actions cannot be disrupted.
        """
        if not force and not self.enabled:
            return None
        try:
            event_id = uuid.uuid4().hex
            ts_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            sid = session_id if session_id is not None else _current_session_id(self._fallback_session_id)
            aid = str(athlete_id) if athlete_id is not None else _current_athlete_id()
            safe_meta = sanitize_metadata(metadata)
            meta_json = json.dumps(safe_meta, ensure_ascii=False, separators=(",", ":"))
            dur = round(float(duration_ms), 2) if duration_ms is not None else None

            record = {
                "event_id": event_id,
                "ts_utc": ts_utc,
                "session_id": sid,
                "category": category,
                "module_id": module_id,
                "feature": feature,
                "action": action,
                "status": status,
                "duration_ms": dur,
                "athlete_id": aid,
                "metadata": safe_meta,
            }
            self.store.append_telemetry_event(
                event_id=event_id,
                ts_utc=ts_utc,
                session_id=sid,
                category=category,
                module_id=module_id,
                feature=feature,
                action=action,
                status=status,
                duration_ms=dur,
                athlete_id=aid,
                metadata_json=meta_json,
            )
            self._append_jsonl(record)
            log_fn = LOGGER.error if status == "error" else LOGGER.info
            log_fn(
                "telemetry category=%s module=%s feature=%s action=%s status=%s duration_ms=%s meta=%s",
                category,
                module_id,
                feature,
                action,
                status,
                dur,
                meta_json,
            )
            return event_id
        except Exception:
            LOGGER.debug("Telemetry write skipped due to internal error", exc_info=True)
            return None

    def track_page_view(
        self,
        page_id: str,
        *,
        module_id: str = "core",
        duration_ms: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Record a page visit, deduplicated across same-page Streamlit reruns."""
        state = _get_streamlit_session_state()
        if state is not None:
            try:
                if state.get("_telemetry_last_page") == page_id:
                    return None
                state["_telemetry_last_page"] = page_id
            except Exception:
                pass
        return self.track(
            f"page.{page_id}",
            "view",
            category="page_view",
            module_id=module_id,
            duration_ms=duration_ms,
            metadata=metadata,
        )

    def track_tab_view(
        self,
        slot_name: str,
        tab_key_slug: str,
        *,
        module_id: str = "core",
        tab_label: str = "",
        duration_ms: Optional[float] = None,
    ) -> Optional[str]:
        """Record a lazy slot tab activation, deduplicated per slot switch."""
        state = _get_streamlit_session_state()
        dedup_key = f"_telemetry_last_tab_{slot_name}"
        if state is not None:
            try:
                if state.get(dedup_key) == tab_key_slug:
                    return None
                state[dedup_key] = tab_key_slug
            except Exception:
                pass
        return self.track(
            f"tab.{slot_name}.{tab_key_slug}",
            "view",
            category="tab_view",
            module_id=module_id,
            duration_ms=duration_ms,
            metadata={"slot": slot_name, "label": tab_label} if tab_label else {"slot": slot_name},
        )

    def track_value_change(
        self,
        state_key: str,
        current_value: Any,
        *,
        feature: str,
        action: str = "change",
        module_id: str = "core",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Track a control value change only when it differs from the previous rerun."""
        state = _get_streamlit_session_state()
        if state is None:
            return None
        try:
            marker = f"_telemetry_val_{state_key}"
            if marker not in state:
                state[marker] = current_value
                return None
            prev = state[marker]
            if prev == current_value:
                return None
            state[marker] = current_value
            meta = dict(metadata or {})
            meta.setdefault("value", current_value)
            return self.track(feature, action, category="action", module_id=module_id, metadata=meta)
        except Exception:
            return None

    @contextmanager
    def measure(
        self,
        feature: str,
        action: str = "execute",
        *,
        category: str = "action",
        module_id: str = "core",
        athlete_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Context manager that times an operation and logs ok/error automatically."""
        t0 = time.perf_counter()
        extra: Dict[str, Any] = dict(metadata or {})
        try:
            yield extra
        except Exception as exc:
            dur = (time.perf_counter() - t0) * 1000.0
            extra["error_type"] = type(exc).__name__
            self.track(
                feature,
                action,
                category="error",
                module_id=module_id,
                status="error",
                duration_ms=dur,
                athlete_id=athlete_id,
                metadata=extra,
            )
            raise
        else:
            dur = (time.perf_counter() - t0) * 1000.0
            self.track(
                feature,
                action,
                category=category,
                module_id=module_id,
                status="ok",
                duration_ms=dur,
                athlete_id=athlete_id,
                metadata=extra,
            )

    def recent_events(
        self,
        *,
        days: Optional[int] = None,
        module_id: Optional[str] = None,
        category: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 200,
    ) -> pd.DataFrame:
        since_utc = None
        if days is not None and days > 0:
            since_utc = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=int(days))).isoformat()
        return self.store.query_telemetry_events(
            since_utc=since_utc,
            module_id=module_id,
            category=category,
            status=status,
            limit=limit,
        )

    def catalog(self, registry: Optional[Any] = None) -> List[FeatureSpec]:
        """Return canonical feature catalog merged with any dynamic registry pages/slots."""
        specs: Dict[str, FeatureSpec] = {s.feature: s for s in FEATURE_CATALOG}
        if registry is not None:
            for manifest in registry.all_manifests():
                for page in manifest.pages:
                    key = f"page.{page.page_id}"
                    if key not in specs:
                        specs[key] = FeatureSpec(key, manifest.id, f"Page {page.title}", "page")
                for contrib in manifest.slots:
                    if contrib.slot.endswith(".tabs"):
                        key = f"tab.{contrib.slot}.{manifest.id}"
                        if key not in specs:
                            specs[key] = FeatureSpec(key, manifest.id, f"Onglet {contrib.title}", "tab")
        return list(specs.values())

    def usage_summary(
        self,
        *,
        days: Optional[int] = 30,
        registry: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Aggregate usage metrics: KPIs, module adoption, top features, daily series, unused features."""
        since_utc = None
        if days is not None and days > 0:
            since_utc = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=int(days))).isoformat()
        df = self.store.query_telemetry_events(since_utc=since_utc)
        catalog = self.catalog(registry=registry)
        catalog_by_key = {s.feature: s for s in catalog}

        total_events = int(len(df))
        page_views = int((df["category"] == "page_view").sum()) if not df.empty else 0
        actions_count = int((df["category"].isin(["action", "navigation", "tab_view"])).sum()) if not df.empty else 0
        errors_count = int((df["status"] == "error").sum()) if not df.empty else 0
        unique_sessions = int(df["session_id"].nunique()) if not df.empty else 0

        # Per-feature counts
        feat_counts: Dict[str, int] = {}
        feat_last: Dict[str, str] = {}
        if not df.empty:
            grp_f = df.groupby("feature", as_index=False).agg(
                count=("event_id", "count"),
                last_used=("ts_utc", "max"),
            )
            for _, row in grp_f.iterrows():
                fname = str(row["feature"])
                feat_counts[fname] = int(row["count"])
                feat_last[fname] = str(row["last_used"])

        used_catalog = [s for s in catalog if feat_counts.get(s.feature, 0) > 0]
        unused_catalog = [s for s in catalog if feat_counts.get(s.feature, 0) == 0]

        # Build feature rows (sorted by usage desc)
        used_rows = [
            {
                "feature": s.feature,
                "label": s.label,
                "module_id": s.module_id,
                "kind": s.kind,
                "count": feat_counts[s.feature],
                "last_used": feat_last.get(s.feature, ""),
            }
            for s in used_catalog
        ]
        # Include any non-catalog features observed in DB (e.g. event_bus or custom)
        for fname, cnt in feat_counts.items():
            if fname not in catalog_by_key:
                mod = str(df.loc[df["feature"] == fname, "module_id"].iloc[0]) if not df.empty else "core"
                used_rows.append(
                    {
                        "feature": fname,
                        "label": fname,
                        "module_id": mod,
                        "kind": "other",
                        "count": cnt,
                        "last_used": feat_last.get(fname, ""),
                    }
                )
        used_df = (
            pd.DataFrame(used_rows).sort_values("count", ascending=False).reset_index(drop=True)
            if used_rows
            else pd.DataFrame(columns=["feature", "label", "module_id", "kind", "count", "last_used"])
        )

        # Enabled status per module
        enabled_map: Dict[str, bool] = {"core": True}
        module_ids: List[str] = ["core"]
        if registry is not None:
            for m in registry.all_manifests():
                module_ids.append(m.id)
                enabled_map[m.id] = bool(registry.is_enabled(m.id))
        else:
            for s in catalog:
                if s.module_id not in enabled_map:
                    module_ids.append(s.module_id)
                    enabled_map[s.module_id] = True

        unused_rows = [
            {
                "module_id": s.module_id,
                "feature": s.feature,
                "label": s.label,
                "kind": s.kind,
                "module_enabled": enabled_map.get(s.module_id, True),
            }
            for s in unused_catalog
        ]
        unused_df = (
            pd.DataFrame(unused_rows).sort_values(["module_id", "kind", "label"]).reset_index(drop=True)
            if unused_rows
            else pd.DataFrame(columns=["module_id", "feature", "label", "kind", "module_enabled"])
        )

        # Per-module aggregation
        mod_rows: List[Dict[str, Any]] = []
        for mid in module_ids:
            sub = df[df["module_id"] == mid] if not df.empty else pd.DataFrame()
            cat_for_mod = [s for s in catalog if s.module_id == mid]
            used_for_mod = sum(1 for s in cat_for_mod if feat_counts.get(s.feature, 0) > 0)
            avg_dur = (
                round(float(pd.to_numeric(sub["duration_ms"], errors="coerce").dropna().mean()), 1)
                if not sub.empty and sub["duration_ms"].notna().any()
                else None
            )
            mod_rows.append(
                {
                    "module_id": mid,
                    "enabled": enabled_map.get(mid, True),
                    "events": int(len(sub)),
                    "page_views": int((sub["category"] == "page_view").sum()) if not sub.empty else 0,
                    "actions": int(sub["category"].isin(["action", "navigation", "tab_view"]).sum())
                    if not sub.empty
                    else 0,
                    "errors": int((sub["status"] == "error").sum()) if not sub.empty else 0,
                    "features_used": used_for_mod,
                    "features_total": len(cat_for_mod),
                    "avg_duration_ms": avg_dur,
                    "last_used": str(sub["ts_utc"].max()) if not sub.empty else "",
                }
            )
        modules_df = pd.DataFrame(mod_rows).sort_values("events", ascending=False).reset_index(drop=True)

        # Daily activity series
        if not df.empty:
            ts_series = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce", format="mixed")
            daily = (
                df.assign(day=ts_series.dt.strftime("%Y-%m-%d"))
                .groupby("day", as_index=False)
                .agg(
                    events=("event_id", "count"),
                    page_views=("category", lambda s: int((s == "page_view").sum())),
                    actions=("category", lambda s: int(s.isin(["action", "navigation", "tab_view"]).sum())),
                    errors=("status", lambda s: int((s == "error").sum())),
                )
                .sort_values("day")
                .reset_index(drop=True)
            )
        else:
            daily = pd.DataFrame(columns=["day", "events", "page_views", "actions", "errors"])

        adoption_pct = round(100.0 * len(used_catalog) / len(catalog), 1) if catalog else 0.0
        error_rate_pct = round(100.0 * errors_count / total_events, 1) if total_events else 0.0

        return {
            "total_events": total_events,
            "page_views": page_views,
            "actions_count": actions_count,
            "errors_count": errors_count,
            "error_rate_pct": error_rate_pct,
            "unique_sessions": unique_sessions,
            "used_features_count": len(used_catalog),
            "total_features_count": len(catalog),
            "adoption_pct": adoption_pct,
            "modules_df": modules_df,
            "used_df": used_df,
            "unused_df": unused_df,
            "daily_df": daily,
        }

    def export_jsonl_bytes(self) -> bytes:
        """Return the current JSONL action log as UTF-8 bytes (or reconstruct from DuckDB)."""
        with self._file_lock:
            if self.log_path.exists():
                return self.log_path.read_bytes()
        df = self.store.query_telemetry_events(limit=50_000)
        if df.empty:
            return b""
        lines = []
        for _, row in df.iterrows():
            rec = {
                k: (None if pd.isna(v) else (v.isoformat() if hasattr(v, "isoformat") else v))
                for k, v in row.items()
            }
            lines.append(json.dumps(rec, ensure_ascii=False))
        return ("\n".join(lines) + "\n").encode("utf-8")

    def purge(self, *, older_than_days: Optional[int] = None) -> int:
        """Purge telemetry events from DuckDB (and clear JSONL when purging all)."""
        older_than_utc = None
        if older_than_days is not None and older_than_days > 0:
            older_than_utc = (
                dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=int(older_than_days))
            ).isoformat()
        removed = self.store.purge_telemetry_events(older_than_utc=older_than_utc)
        if older_than_utc is None:
            with self._file_lock:
                for p in (
                    self.log_path,
                    *(self.log_dir / f"actions.{i}.jsonl" for i in range(1, _LOG_BACKUP_COUNT + 1)),
                ):
                    try:
                        if p.exists():
                            p.unlink()
                    except OSError:
                        pass
        return removed
