"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Strava integration slot (GDPR archive import + API sync + cache rebuild).
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from core.events import ActivitiesImported
from persistence.repositories import SettingsRepo, TokensRepo
from services.strava_archive_service import StravaArchiveService
from services.strava_service import StravaService
from utils.coercion import coerce_int


def render_strava_settings_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `settings.integrations`: Strava GDPR archive import and OAuth/API sync."""
    athlete_id = ctx.get("athlete_id")
    if not athlete_id:
        st.warning("Ajoutez un athlète avant d'importer ou synchroniser Strava.")
        return

    st.markdown("#### Archive GDPR Strava (ZIP)")
    st.caption("Importe l'historique officiel « Download Your Data » en fusion sans doublons.")
    archive_file = st.file_uploader("ZIP d'archive Strava", type=["zip"], key="mod_strava_zip")
    if st.button("Importer l'archive Strava", key="mod_strava_imp", disabled=archive_file is None):
        try:
            svc = StravaArchiveService(storage=api.store, config=api.config)
            with st.status("Import de l'archive Strava...", expanded=True) as status:
                bar = st.progress(0.0)
                txt = st.empty()

                def _cb(cur: int, tot: int, name: str) -> None:
                    if tot > 0:
                        bar.progress(cur / tot)
                        txt.text(f"{cur}/{tot} — {name}")

                res = svc.import_strava_archive(archive_file.getvalue(), athlete_id, progress_callback=_cb)
                bar.progress(1.0)
                status.update(label="Import Strava terminé", state="complete")
            touched = res.get("touched_ids") or []
            if touched:
                api.events.publish(
                    ActivitiesImported(athlete_id=athlete_id, activity_ids=tuple(touched), source="strava_archive")
                )
            st.success(
                f"{res.get('imported', 0)} nouvelle(s), {res.get('merged', 0)} fusionnée(s), "
                f"{res.get('already_complete', 0)} déjà complète(s)."
            )
            st.cache_data.clear()
        except Exception as exc:
            st.error(f"Import archive Strava impossible : {exc}")

    st.markdown("#### Synchronisation API Strava")
    cfg = api.config
    missing = [
        k
        for k, v in (
            ("STRAVA_CLIENT_ID", cfg.strava_client_id),
            ("STRAVA_CLIENT_SECRET", cfg.strava_client_secret),
            ("STRAVA_REDIRECT_URI", cfg.strava_redirect_uri),
            ("ENCRYPTION_KEY", cfg.encryption_key),
        )
        if not v
    ]
    if missing:
        st.info(f"Variables `.env` manquantes pour l'API Strava : {', '.join(missing)}.")
        return

    strava_svc = StravaService(storage=api.store, config=cfg)
    tokens = TokensRepo(api.store).list(athleteId=athlete_id)
    connected = not tokens.empty and "provider" in tokens.columns and (tokens["provider"] == "strava").any()
    if not connected:
        auth_url = strava_svc.authorization_url(state=athlete_id, approval_prompt="auto")
        st.link_button("Connecter Strava (OAuth)", auth_url)
        return

    settings = SettingsRepo(api.store).get("coach-1") or {}
    days = coerce_int(settings.get("stravaSyncDays"), 14)
    c1, c2 = st.columns(2)
    if c1.button(f"Synchroniser les {days} derniers jours", type="primary", key="mod_strava_sync"):
        with st.spinner("Synchronisation Strava..."):
            imported = strava_svc.sync_last_n_days(athlete_id, days)
        if imported:
            api.events.publish(
                ActivitiesImported(athlete_id=athlete_id, activity_ids=tuple(imported), source="strava_api")
            )
            st.success(f"{len(imported)} activité(s) Strava synchronisée(s).")
        else:
            st.info("Aucune nouvelle activité Strava.")
    if c2.button("Reconstruire depuis le cache Strava", key="mod_strava_rebuild"):
        with st.spinner("Reconstruction depuis le cache..."):
            rebuilt = strava_svc.rebuild_from_cache(athlete_id)
        st.success(f"{len(rebuilt)} activité(s) reconstruite(s) depuis le cache.")
