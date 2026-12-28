"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Strava integration slot (GDPR archive import + OAuth/API sync + cache rebuild).
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from core.events import ActivitiesImported
from persistence.repositories import SettingsRepo, TokensRepo
from services.strava_archive_service import StravaArchiveService
from services.strava_service import StravaApiError, StravaService
from utils.coercion import coerce_int


def _handle_oauth_callback(api: Any, strava_svc: StravaService, athlete_id: str) -> None:
    """Exchange OAuth `?code=...` returned by Strava redirect if present."""
    code = st.query_params.get("code")
    if not code:
        return
    try:
        with api.telemetry.measure(
            "strava.oauth_callback", "connect", module_id="integrations_strava", athlete_id=athlete_id
        ):
            with st.spinner("Finalisation de la connexion Strava..."):
                strava_svc.exchange_code(athlete_id, str(code))
        st.query_params.clear()
        st.success("Compte Strava connecté avec succès.")
    except StravaApiError as exc:
        st.error(exc.user_message)
    except Exception as exc:
        st.error(f"Connexion OAuth Strava échouée : {exc}")


def render_strava_settings_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `settings.integrations`: Strava GDPR archive import and OAuth/API sync."""
    athlete_id = ctx.get("athlete_id")
    if not athlete_id:
        st.warning("Ajoutez un athlète avant d'importer ou synchroniser Strava.")
        return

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
    else:
        strava_svc = StravaService(storage=api.store, config=cfg)
        _handle_oauth_callback(api, strava_svc, athlete_id)

        tokens = TokensRepo(api.store).list(athleteId=athlete_id)
        connected = (
            not tokens.empty and "provider" in tokens.columns and (tokens["provider"] == "strava").any()
        )
        if not connected:
            try:
                auth_url = strava_svc.authorization_url(state=athlete_id, approval_prompt="auto")
                st.link_button("Connecter Strava (OAuth)", auth_url, type="primary")
            except Exception as exc:
                st.error(f"Configuration OAuth Strava invalide : {exc}")
        else:
            settings = SettingsRepo(api.store).get("coach-1") or {}
            days = coerce_int(settings.get("stravaSyncDays"), 14)
            c1, c2, c3 = st.columns([2, 2, 1.2])
            if c1.button(
                f"Synchroniser les {days} derniers jours",
                type="primary",
                key="mod_strava_sync",
                use_container_width=True,
            ):
                try:
                    with api.telemetry.measure(
                        "strava.sync",
                        "sync",
                        module_id="integrations_strava",
                        athlete_id=athlete_id,
                        metadata={"days": int(days)},
                    ) as meta:
                        with st.spinner("Synchronisation Strava..."):
                            imported = strava_svc.sync_last_n_days(athlete_id, days)
                        stats = strava_svc.last_sync_stats or {}
                        dups = int(stats.get("duplicates_skipped", 0))
                        meta["imported"] = len(imported)
                        meta["duplicates_skipped"] = dups
                    if imported:
                        api.events.publish(
                            ActivitiesImported(
                                athlete_id=athlete_id,
                                activity_ids=tuple(imported),
                                source="strava_api",
                            )
                        )
                        extra = f" ({dups} doublon(s) Garmin/Strava évité(s))" if dups else ""
                        st.success(f"{len(imported)} activité(s) Strava synchronisée(s){extra}.")
                        st.cache_data.clear()
                    elif dups:
                        st.info(f"Aucune nouvelle activité ({dups} doublon(s) déjà présent(s) via Garmin).")
                    else:
                        st.info("Aucune nouvelle activité Strava.")
                except StravaApiError as exc:
                    st.error(exc.user_message)
                except Exception as exc:
                    st.error(f"La synchronisation Strava a échoué : {exc}")
            if c2.button(
                "Reconstruire depuis le cache Strava",
                key="mod_strava_rebuild",
                use_container_width=True,
            ):
                try:
                    with api.telemetry.measure(
                        "strava.rebuild_cache",
                        "rebuild",
                        module_id="integrations_strava",
                        athlete_id=athlete_id,
                    ) as meta:
                        with st.spinner("Reconstruction depuis le cache..."):
                            rebuilt = strava_svc.rebuild_from_cache(athlete_id)
                        meta["rebuilt"] = len(rebuilt)
                    st.success(f"{len(rebuilt)} activité(s) reconstruite(s) depuis le cache.")
                    st.cache_data.clear()
                except Exception as exc:
                    st.error(f"Reconstruction cache Strava impossible : {exc}")
            if c3.button("Déconnecter", key="mod_strava_disconnect", use_container_width=True):
                strava_svc.disconnect(athlete_id)
                api.telemetry.track(
                    "strava.disconnect", "disconnect", module_id="integrations_strava", athlete_id=athlete_id
                )
                st.toast("Session Strava déconnectée.")
                st.rerun()

    st.divider()
    st.markdown("#### Archive GDPR Strava (ZIP)")
    st.caption("Importe l'historique officiel « Download Your Data » en fusion sans doublons.")
    archive_file = st.file_uploader("ZIP d'archive Strava", type=["zip"], key="mod_strava_zip")
    if st.button("Importer l'archive Strava", key="mod_strava_imp", disabled=archive_file is None):
        try:
            svc = StravaArchiveService(storage=api.store, config=api.config)
            with api.telemetry.measure(
                "strava.import_archive",
                "import",
                module_id="integrations_strava",
                athlete_id=athlete_id,
            ) as meta:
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
                meta["imported"] = int(res.get("imported", 0))
                meta["merged"] = int(res.get("merged", 0))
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
