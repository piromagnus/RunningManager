"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Garmin integration slot (GDPR/FIT ZIP archive import + Fernet-encrypted API sync).
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from core.events import ActivitiesImported
from services.garmin_archive_service import GarminArchiveService
from services.garmin_import_api import GarminImportService


def render_garmin_settings_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `settings.integrations`: Garmin archive ZIP import and API sync."""
    athlete_id = ctx.get("athlete_id")
    if not athlete_id:
        st.warning("Ajoutez un athlète avant d'importer ou synchroniser Garmin.")
        return

    st.markdown("#### Archive Garmin (ZIP)")
    st.caption("Importe un export GDPR Garmin Connect ou un ZIP de traces FIT/GPX/TCX sans doublons.")
    archive_file = st.file_uploader("ZIP d'archive Garmin", type=["zip"], key="mod_garmin_zip")
    if st.button("Importer l'archive Garmin", key="mod_garmin_imp", disabled=archive_file is None):
        try:
            svc = GarminArchiveService(storage=api.store, config=api.config)
            with st.status("Import de l'archive Garmin...", expanded=True) as status:
                bar = st.progress(0.0)
                txt = st.empty()

                def _cb(cur: int, tot: int, name: str) -> None:
                    if tot > 0:
                        bar.progress(cur / tot)
                        txt.text(f"{cur}/{tot} — {name}")

                res = svc.import_garmin_archive(archive_file.getvalue(), athlete_id, progress_callback=_cb)
                bar.progress(1.0)
                status.update(label="Import Garmin terminé", state="complete")
            touched = res.get("touched_ids") or []
            if touched:
                api.events.publish(
                    ActivitiesImported(athlete_id=athlete_id, activity_ids=tuple(touched), source="garmin_archive")
                )
            st.success(
                f"{res.get('imported', 0)} nouvelle(s), {res.get('merged', 0)} fusionnée(s), "
                f"{res.get('already_complete', 0)} déjà complète(s)."
            )
            st.cache_data.clear()
        except Exception as exc:
            st.error(f"Import archive Garmin impossible : {exc}")

    st.markdown("#### Synchronisation API Garmin Connect")
    api_svc = GarminImportService(storage=api.store, config=api.config)
    if not api_svc.is_ready or not api.config.encryption_key:
        st.info("Renseignez GARMIN_EMAIL, GARMIN_PASSWORD et ENCRYPTION_KEY dans `.env` pour activer la sync API.")
        return

    c1, c2 = st.columns(2)
    mfa = c1.text_input("Code MFA Garmin (optionnel)", type="password", key="mod_garmin_mfa")
    days = c2.number_input("Jours à synchroniser", 1, 365, 14, key="mod_garmin_days")
    if st.button(f"Synchroniser {int(days)} jours Garmin", type="primary", key="mod_garmin_sync"):
        try:
            with st.spinner("Synchronisation Garmin..."):
                imported = api_svc.sync_last_n_days(athlete_id, int(days), mfa_code=mfa or None)
            if imported:
                api.events.publish(
                    ActivitiesImported(athlete_id=athlete_id, activity_ids=tuple(imported), source="garmin_api")
                )
                st.success(f"{len(imported)} activité(s) Garmin synchronisée(s).")
            else:
                st.info("Aucune nouvelle activité Garmin.")
        except Exception as exc:
            st.error(f"La synchronisation Garmin a échoué : {exc}")
