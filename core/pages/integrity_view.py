"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Settings block that reports and repairs missing or shuffled timeseries.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from services.data_integrity_service import DataIntegrityService


def render_integrity_block(api: Any) -> None:
    """Show missing or shuffled timeseries and offer to repair them from local files."""
    st.markdown("#### Intégrité des données")
    service = DataIntegrityService(api.store, api.config)
    report = service.check()
    if report.ok:
        st.caption(f"✅ {report.activities} activités vérifiées : séries temporelles complètes et ordonnées.")
        return
    st.warning(
        f"{len(report.missing)} série(s) manquante(s), {len(report.unordered)} dans le désordre, "
        f"{len(report.unflagged)} mal signalée(s) sur {report.activities} activités."
    )
    if st.button("Réparer depuis les fichiers locaux", type="primary", width="stretch"):
        with api.telemetry.measure("settings.repair_integrity", "repair", module_id="core") as meta:
            with st.spinner("Réparation en cours..."):
                result = service.repair()
            meta["restored"] = len(result.restored)
            meta["reordered"] = len(result.reordered)
        st.success(f"{len(result.restored)} série(s) restaurée(s), {len(result.reordered)} réordonnée(s).")
        if result.unrecoverable:
            st.info(f"{len(result.unrecoverable)} activité(s) sans fichier local : relancez une synchronisation.")
