"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Streamlit controls for importing activities from Garmin GDPR ZIP archives
or through the Garmin Connect API.
"""

from __future__ import annotations

import streamlit as st

from persistence.csv_storage import CsvStorage
from services.garmin_archive_service import GarminArchiveService
from services.garmin_import_api import GarminImportService
from utils.config import Config


def _render_garmin_archive_import(
    storage: CsvStorage,
    config: Config,
    athlete_id: str,
) -> None:
    """Render the Garmin GDPR / FIT ZIP archive uploader."""
    st.markdown("#### Archive Garmin (ZIP)")
    st.caption(
        "Charge l'historique depuis un ZIP d'export GDPR Garmin Connect "
        "(« Exporter vos données ») ou un ZIP de traces FIT/GPX/TCX. "
        "Mêmes Activity ID → fusion sans doublons avec la synchro API."
    )
    archive_file = st.file_uploader(
        "ZIP d'archive Garmin",
        type=["zip"],
        key="garmin-archive-zip",
    )
    if st.button(
        "Importer l’archive Garmin",
        key="garmin-import-archive",
        disabled=archive_file is None,
    ):
        try:
            archive_service = GarminArchiveService(storage=storage, config=config)
            status_container = st.status("Import de l'archive Garmin...", expanded=True)
            with status_container:
                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_archive_progress(
                    current: int, total: int, activity_name: str
                ) -> None:
                    if total > 0:
                        progress_bar.progress(current / total)
                        status_text.text(
                            f"Import archive: {current}/{total} — {activity_name}"
                        )
                    else:
                        status_text.text("Préparation de l'import...")

                result = archive_service.import_garmin_archive(
                    archive_file.getvalue(),
                    athlete_id,
                    progress_callback=update_archive_progress,
                )
                progress_bar.progress(1.0)
                status_text.text("Import terminé.")
                st.write(
                    f"✓ Importées: {result.get('imported', 0)} · "
                    f"fusionnées: {result.get('merged', 0)} · "
                    f"déjà complètes: {result.get('already_complete', 0)}"
                )
                if result.get("missing_file") or result.get("parse_failed"):
                    st.write(
                        f"Fichiers manquants: {result.get('missing_file', 0)} · "
                        f"échecs de parse: {result.get('parse_failed', 0)}"
                    )
            status_container.update(label="Import archive terminé", state="complete")
            st.success(
                f"Archive Garmin importée — {result.get('imported', 0)} nouvelle(s), "
                f"{result.get('merged', 0)} fusionnée(s), "
                f"{result.get('already_complete', 0)} déjà complète(s)."
            )
            st.session_state["garmin_last_archive"] = result
            st.cache_data.clear()
        except Exception as exc:  # pragma: no cover - runtime archive failures
            st.error(f"Import de l'archive Garmin impossible : {exc}")


def render_garmin_sync(
    storage: CsvStorage,
    config: Config,
    athlete_id: str | None,
) -> None:
    """Render Garmin archive import and manual Garmin Connect API sync actions."""
    if not athlete_id:
        st.warning("Ajoutez un athlète avant de synchroniser ou d'importer Garmin.")
        return

    _render_garmin_archive_import(storage, config, athlete_id)

    st.markdown("#### Synchronisation API Garmin Connect")
    service = GarminImportService(storage=storage, config=config)
    if not service.is_ready:
        st.info(
            "Renseignez GARMIN_EMAIL, GARMIN_PASSWORD et ENCRYPTION_KEY dans "
            "le fichier .env puis redémarrez RunningManager."
        )
        return

    mfa_code = st.text_input(
        "Code MFA Garmin (uniquement si demandé)",
        type="password",
        key="garmin-mfa-code",
    )
    days = st.number_input(
        "Jours à synchroniser avec Garmin",
        min_value=1,
        max_value=365,
        value=14,
        step=1,
        key="garmin-sync-days",
    )
    if st.button(
        f"Synchroniser les {int(days)} derniers jours avec Garmin",
        key="garmin-sync",
        type="primary",
    ):
        try:
            with st.spinner("Synchronisation Garmin en cours..."):
                imported = service.sync_last_n_days(
                    athlete_id,
                    int(days),
                    mfa_code=mfa_code or None,
                )
        except Exception as exc:
            st.error(f"La synchronisation Garmin a échoué\u00a0: {exc}")
            return

        stats = service.last_sync_stats
        imported_count = len(imported)
        if imported_count:
            st.success(
                f"{imported_count} activité(s) Garmin importée(s), dont "
                f"{stats.get('timeseries_count', 0)} avec données détaillées."
            )
            st.cache_data.clear()
        else:
            st.info(f"Aucune nouvelle activité Garmin sur les {int(days)} derniers jours.")
        if stats.get("invalid_date_count"):
            st.warning(
                f"{stats['invalid_date_count']} activité(s) ignorée(s) car leur "
                "date de début était invalide."
            )
