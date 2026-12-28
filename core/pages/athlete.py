"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core Athlete & Thresholds management page (< 200 lines).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from persistence.repositories import AthletesRepo, ThresholdsRepo
from utils.coercion import coerce_float


def render_athlete_page(api: Any) -> None:
    """Render Athlete profile and threshold management."""
    st.title("Athlete")
    athletes_repo = AthletesRepo(api.store)
    thresholds_repo = ThresholdsRepo(api.store)

    ath_df = athletes_repo.list()
    tab_profiles, tab_thresholds = st.tabs(["Profils athlètes", "Seuils (FC / allure)"])

    with tab_profiles:
        with st.expander("Ajouter un athlète", expanded=ath_df.empty):
            with st.form("add_athlete_form", clear_on_submit=True):
                c1, c2, c3 = st.columns(3)
                name = c1.text_input("Nom")
                hr_rest = c2.number_input("FC repos (bpm)", min_value=30, max_value=120, value=55)
                hr_max = c3.number_input("FC max (bpm)", min_value=120, max_value=230, value=195)
                c4, c5 = st.columns(2)
                vma = c4.number_input("VMA / Seuil (km/h)", min_value=5.0, max_value=26.0, value=16.0, step=0.1)
                weight = c5.number_input("Poids (kg)", min_value=35.0, max_value=140.0, value=70.0, step=0.5)
                if st.form_submit_button("Ajouter l'athlète", type="primary"):
                    if not name.strip():
                        st.error("Le nom est requis.")
                    else:
                        athletes_repo.create(
                            {
                                "name": name.strip(),
                                "hrRest": int(hr_rest),
                                "hrMax": int(hr_max),
                                "vmaKmh": float(vma),
                                "weightKg": float(weight),
                            }
                        )
                        api.telemetry.track("athlete.create", "submit", module_id="core")
                        st.success(f"Athlète « {name.strip()} » ajouté.")
                        st.rerun()

        if ath_df.empty:
            st.info("Aucun athlète enregistré.")
            return

        options = {
            f"{row.get('name') or 'Sans nom'} ({row['athleteId']})": str(row["athleteId"])
            for _, row in ath_df.iterrows()
        }
        chosen = st.selectbox("Athlète à éditer", list(options.keys()), key="athlete_edit_sel")
        athlete_id = options[chosen]
        row = athletes_repo.get(athlete_id) or {}

        with st.form("edit_athlete_form"):
            c1, c2, c3 = st.columns(3)
            e_name = c1.text_input("Nom", value=str(row.get("name") or ""))
            e_rest = c2.number_input(
                "FC repos", min_value=30, max_value=120, value=int(coerce_float(row.get("hrRest"), 55))
            )
            e_max = c3.number_input(
                "FC max", min_value=120, max_value=230, value=int(coerce_float(row.get("hrMax"), 195))
            )
            c4, c5 = st.columns(2)
            e_vma = c4.number_input(
                "VMA (km/h)",
                min_value=5.0,
                max_value=26.0,
                value=float(coerce_float(row.get("vmaKmh"), 16.0)),
                step=0.1,
            )
            e_weight = c5.number_input(
                "Poids (kg)",
                min_value=35.0,
                max_value=140.0,
                value=float(coerce_float(row.get("weightKg"), 70.0)),
                step=0.5,
            )
            if st.form_submit_button("Enregistrer", type="primary"):
                updated = dict(row)
                updated.update(
                    {
                        "name": e_name.strip(),
                        "hrRest": int(e_rest),
                        "hrMax": int(e_max),
                        "vmaKmh": float(e_vma),
                        "weightKg": float(e_weight),
                    }
                )
                athletes_repo.update(athlete_id, updated)
                api.telemetry.track("athlete.update", "submit", module_id="core", athlete_id=athlete_id)
                st.success("Profil athlète mis à jour.")
                st.rerun()

    with tab_thresholds:
        if ath_df.empty:
            st.info("Ajoutez d'abord un athlète.")
            return
        th_df = thresholds_repo.list(athleteId=athlete_id)
        if not th_df.empty:
            edited = st.data_editor(th_df, use_container_width=True, num_rows="dynamic", key="th_editor")
            if st.button("Sauvegarder les seuils", type="primary"):
                all_th = thresholds_repo.list()
                other = (
                    all_th[all_th["athleteId"].astype(str) != athlete_id]
                    if not all_th.empty and "athleteId" in all_th.columns
                    else pd.DataFrame(columns=thresholds_repo.headers)
                )
                edited_clean = edited.copy()
                edited_clean["athleteId"] = athlete_id
                combined = pd.concat([other, edited_clean], ignore_index=True)
                api.store.write_csv(thresholds_repo.file_name, combined)
                api.telemetry.track(
                    "athlete.save_thresholds",
                    "save",
                    module_id="core",
                    athlete_id=athlete_id,
                    metadata={"rows": len(edited_clean)},
                )
                st.success("Seuils enregistrés.")
                st.rerun()
        else:
            st.info("Aucun seuil défini pour cet athlète.")
            with st.form("add_threshold_form", clear_on_submit=True):
                c1, c2, c3, c4 = st.columns(4)
                t_name = c1.text_input("Nom du seuil", value="Seuil")
                hr_min = c2.number_input("FC min", 40, 220, 150)
                hr_max_v = c3.number_input("FC max", 40, 220, 175)
                pace = c4.number_input("Allure cible (km/h)", 4.0, 25.0, 13.5, step=0.1)
                if st.form_submit_button("Ajouter un seuil"):
                    thresholds_repo.create(
                        {
                            "athleteId": athlete_id,
                            "name": t_name.strip() or "Seuil",
                            "hrMin": int(hr_min),
                            "hrMax": int(hr_max_v),
                            "speedKmh": float(pace),
                        }
                    )
                    api.telemetry.track("athlete.add_threshold", "submit", module_id="core", athlete_id=athlete_id)
                    st.success("Seuil ajouté.")
                    st.rerun()
