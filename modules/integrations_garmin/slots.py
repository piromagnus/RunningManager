"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Garmin integration slot (GDPR/FIT ZIP archive import + direct in-UI Garmin Connect
login with 2-step MFA and Fernet-encrypted session tokens).
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from core.events import ActivitiesImported
from core.ingestion.metadata import ActivityMetadataService
from services.garmin_archive_service import GarminArchiveService
from services.garmin_import_api import GarminImportService

_MFA_STATE_KEY = "_garmin_pending_mfa"


def _render_garmin_login_ui(api: Any, api_svc: GarminImportService) -> None:
    """Render direct Garmin Connect login (with upfront or 2-step MFA code), no .env needed."""
    pending = st.session_state.get(_MFA_STATE_KEY)
    if pending:
        method = str(pending.get("mfa_method") or "").strip().lower()
        method_hint = {
            "email": "par email",
            "sms": "par SMS",
            "totp": "dans votre application d'authentification",
        }.get(method, "(email / SMS / application d'authentification)")
        st.info(f"Garmin demande un code de vérification {method_hint}. Saisissez-le ci-dessous.")
        with st.form("mod_garmin_mfa_form", clear_on_submit=True):
            code = st.text_input(
                "Code de vérification / MFA Garmin",
                placeholder="Ex: 123456",
                key="mod_garmin_mfa_code",
            )
            c_ok, c_cancel = st.columns(2)
            submitted = c_ok.form_submit_button(
                "Valider le code", type="primary", use_container_width=True
            )
            cancelled = c_cancel.form_submit_button("Annuler", use_container_width=True)
        if cancelled:
            api.telemetry.track("garmin.mfa_cancel", "cancel", module_id="integrations_garmin")
            st.session_state.pop(_MFA_STATE_KEY, None)
            st.rerun()
        if submitted:
            try:
                with api.telemetry.measure("garmin.mfa_verify", "submit", module_id="integrations_garmin"):
                    with st.spinner("Validation du code Garmin..."):
                        api_svc.complete_mfa(
                            pending["client"],
                            pending["mfa_state"],
                            code,
                            domain=pending["domain"],
                            account_hint=pending["account_hint"],
                        )
                st.session_state.pop(_MFA_STATE_KEY, None)
                st.success("Compte Garmin Connect connecté (jeton chiffré enregistré).")
                st.rerun()
            except Exception as exc:
                st.error(f"Validation MFA échouée : {exc}")
        return

    st.caption(
        "Connectez-vous directement avec vos identifiants Garmin Connect. "
        "Votre mot de passe n'est jamais enregistré : seul le jeton de session chiffré (Fernet) est conservé."
    )
    with st.form("mod_garmin_login_form", clear_on_submit=True):
        email = st.text_input("Email Garmin Connect", placeholder="vous@exemple.com")
        password = st.text_input("Mot de passe Garmin", type="password")
        c_mfa, c_dom = st.columns([2, 1])
        mfa_upfront = c_mfa.text_input(
            "Code MFA / vérification (optionnel)",
            placeholder="Laissez vide si reçu par email/SMS",
        )
        domain = c_dom.selectbox("Domaine Garmin", ["garmin.com", "garmin.cn"], index=0)
        submitted = st.form_submit_button(
            "Se connecter à Garmin Connect", type="primary", use_container_width=True
        )

    if submitted:
        try:
            with api.telemetry.measure(
                "garmin.connect",
                "connect",
                module_id="integrations_garmin",
                metadata={"domain": domain, "has_upfront_mfa": bool(mfa_upfront)},
            ) as meta:
                with st.spinner("Connexion à Garmin Connect..."):
                    res = api_svc.connect(
                        email=email,
                        password=password,
                        domain=domain,
                        mfa_code=mfa_upfront or None,
                    )
                meta["status"] = res.status
            if res.status == "needs_mfa":
                st.session_state[_MFA_STATE_KEY] = {
                    "client": res.client,
                    "mfa_state": res.mfa_state,
                    "mfa_method": res.mfa_method,
                    "domain": res.domain,
                    "account_hint": res.account_hint,
                }
                st.rerun()
            st.success("Compte Garmin Connect connecté (jeton chiffré enregistré).")
            st.rerun()
        except Exception as exc:
            st.error(f"Connexion Garmin impossible : {exc}")


def render_garmin_settings_slot(api: Any, ctx: Dict[str, Any]) -> None:
    """Slot `settings.integrations`: Garmin archive ZIP import and direct API sync."""
    athlete_id = ctx.get("athlete_id")
    if not athlete_id:
        st.warning("Ajoutez un athlète avant d'importer ou synchroniser Garmin.")
        return

    st.markdown("#### Synchronisation API Garmin Connect")
    api_svc = GarminImportService(storage=api.store, config=api.config)

    if not api_svc.has_encryption_key:
        st.warning(
            "Définissez `ENCRYPTION_KEY` dans `.env` pour chiffrer le jeton de session Garmin en sécurité."
        )
    else:
        conn = api_svc.connection_info()
        if not conn.connected:
            _render_garmin_login_ui(api, api_svc)
        else:
            who = conn.display_name or conn.account_hint or "Compte Garmin"
            st.success(f"Connecté à Garmin Connect ({who} · `{conn.domain}`)")
            c_days, c_sync, c_disc = st.columns([1.2, 2, 1.2])
            days = c_days.number_input("Jours", 1, 365, 14, key="mod_garmin_days")
            if c_sync.button(
                f"Synchroniser {int(days)} jours Garmin",
                type="primary",
                key="mod_garmin_sync",
                use_container_width=True,
            ):
                try:
                    with api.telemetry.measure(
                        "garmin.sync",
                        "sync",
                        module_id="integrations_garmin",
                        athlete_id=athlete_id,
                        metadata={"days": int(days)},
                    ) as meta:
                        with st.status("Synchronisation Garmin Connect...", expanded=True) as status:
                            bar = st.progress(0.0)
                            txt = st.empty()

                            def _sync_cb(done: int, tot: int, stage: str, detail: str) -> None:
                                frac = {
                                    "auth": 0.05,
                                    "list": 0.12,
                                    "fetch": 0.15 + 0.65 * (done / max(tot, 1)),
                                    "persist": 0.85,
                                    "metrics": 0.92,
                                    "done": 1.0,
                                }.get(stage, 0.5)
                                bar.progress(min(max(frac, 0.0), 1.0))
                                suffix = f" ({done}/{tot})" if stage == "fetch" and tot > 0 else ""
                                txt.text(f"{detail}{suffix}")

                            imported = api_svc.sync_last_n_days(
                                athlete_id, int(days), progress_callback=_sync_cb
                            )
                            stats = api_svc.last_sync_stats or {}
                            timings = stats.get("timings_ms") or {}
                            total_s = round(float(timings.get("total_ms", 0.0)) / 1000.0, 2)
                            status.update(
                                label=f"Synchronisation Garmin terminée en {total_s} s",
                                state="complete",
                            )
                        dups = int(stats.get("duplicates_skipped", 0))
                        props = int(stats.get("remote_proposals_count", 0))
                        meta["imported"] = len(imported)
                        meta["duplicates_skipped"] = dups
                        meta["proposals"] = props
                        meta["timings_ms"] = timings
                    if timings:
                        st.caption(
                            f"⏱️ Temps : total {total_s} s · "
                            f"liste {round(timings.get('list_ms', 0) / 1000, 2)} s · "
                            f"téléchargement {round(timings.get('fetch_ms', 0) / 1000, 2)} s · "
                            f"DB {round(timings.get('persist_ms', 0) / 1000, 2)} s · "
                            f"métriques {round(timings.get('metrics_ms', 0) / 1000, 2)} s"
                        )
                    if imported:
                        api.events.publish(
                            ActivitiesImported(
                                athlete_id=athlete_id,
                                activity_ids=tuple(imported),
                                source="garmin_api",
                            )
                        )
                        parts = []
                        if dups:
                            parts.append(f"{dups} doublon(s) Strava évité(s)")
                        if props:
                            parts.append(f"{props} modification(s) titre/description détectée(s)")
                        extra = f" ({', '.join(parts)})" if parts else ""
                        st.success(f"{len(imported)} activité(s) Garmin synchronisée(s){extra}.")
                        st.cache_data.clear()
                    elif props:
                        st.warning(
                            f"Aucune nouvelle activité, mais {props} modification(s) de titre/description "
                            "détectée(s) sur Garmin ci-dessous."
                        )
                    elif dups:
                        st.info(f"Aucune nouvelle activité ({dups} doublon(s) déjà présent(s) via Strava).")
                    else:
                        st.info("Aucune nouvelle activité Garmin.")
                except Exception as exc:
                    st.error(f"La synchronisation Garmin a échoué : {exc}")
            if c_disc.button("Déconnecter", key="mod_garmin_disconnect", use_container_width=True):
                api_svc.disconnect()
                api.telemetry.track(
                    "garmin.disconnect", "disconnect", module_id="integrations_garmin", athlete_id=athlete_id
                )
                st.session_state.pop(_MFA_STATE_KEY, None)
                st.toast("Session Garmin déconnectée.")
                st.rerun()

            meta_svc = ActivityMetadataService(api.store)
            pending_list = meta_svc.list_pending_proposals(athlete_id)
            if pending_list:
                st.markdown(f"##### 🔔 Modifications Garmin proposées ({len(pending_list)})")
                for prop in pending_list:
                    with st.container(border=True):
                        if prop.proposed_name is not None:
                            st.markdown(
                                f"**Activité `{prop.activity_id}`** — Titre : "
                                f"« {prop.current_name or '—'} » → **{prop.proposed_name}**"
                            )
                        if prop.proposed_description is not None:
                            st.markdown(
                                f"**Description** : « {prop.current_description or '—'} » → "
                                f"{prop.proposed_description}"
                            )
                        b_ok, b_no = st.columns(2)
                        if b_ok.button(
                            "✅ Appliquer",
                            key=f"garmin_prop_ok_{prop.activity_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            meta_svc.accept_proposal(prop.activity_id)
                            api.telemetry.track(
                                "garmin.accept_proposal",
                                "click",
                                module_id="integrations_garmin",
                                athlete_id=athlete_id,
                                metadata={"activity_id": prop.activity_id},
                            )
                            st.rerun()
                        if b_no.button(
                            "❌ Garder ma version",
                            key=f"garmin_prop_no_{prop.activity_id}",
                            use_container_width=True,
                        ):
                            meta_svc.dismiss_proposal(prop.activity_id)
                            api.telemetry.track(
                                "garmin.dismiss_proposal",
                                "click",
                                module_id="integrations_garmin",
                                athlete_id=athlete_id,
                                metadata={"activity_id": prop.activity_id},
                            )
                            st.rerun()

    st.divider()
    st.markdown("#### Archive Garmin (ZIP)")
    st.caption("Importe un export GDPR Garmin Connect ou un ZIP de traces FIT/GPX/TCX sans doublons.")
    archive_file = st.file_uploader("ZIP d'archive Garmin", type=["zip"], key="mod_garmin_zip")
    if st.button("Importer l'archive Garmin", key="mod_garmin_imp", disabled=archive_file is None):
        try:
            svc = GarminArchiveService(storage=api.store, config=api.config)
            with api.telemetry.measure(
                "garmin.import_archive",
                "import",
                module_id="integrations_garmin",
                athlete_id=athlete_id,
            ) as meta:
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
                meta["imported"] = int(res.get("imported", 0))
                meta["merged"] = int(res.get("merged", 0))
            touched = res.get("touched_ids") or []
            if touched:
                api.events.publish(
                    ActivitiesImported(athlete_id=athlete_id, activity_ids=tuple(touched), source="garmin_archive")
                )
            dups = int(res.get("duplicates_skipped", 0))
            dup_txt = f", {dups} doublon(s) Strava évité(s)" if dups else ""
            st.success(
                f"{res.get('imported', 0)} nouvelle(s), {res.get('merged', 0)} fusionnée(s), "
                f"{res.get('already_complete', 0)} déjà complète(s){dup_txt}."
            )
            st.cache_data.clear()
        except Exception as exc:
            st.error(f"Import archive Garmin impossible : {exc}")
