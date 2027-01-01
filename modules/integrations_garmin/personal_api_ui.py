"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Streamlit UI for the experimental official Garmin Connect Personal API integration.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd
import streamlit as st

from core.events import ActivitiesImported
from core.ingestion.metadata import ActivityMetadataService
from services.garmin_personal_api import (
    DEFAULT_DETAIL_DAYS_CAP,
    DEFAULT_DISABLED_ENDPOINTS,
    ENDPOINT_CATALOG,
    PERSONAL_API_PORTAL_URLS,
    GarminPersonalImportService,
)

_STATUS_BADGES = {
    "ok": "✅ OK",
    "empty": "⚪ Vide",
    "skipped": "⏭️ Ignoré",
    "error": "⚠️ Erreur",
}

_STAGE_PROGRESS = {
    "auth": 0.04,
    "profile": 0.10,
    "activities_list": 0.16,
    "activities_fetch": 0.20,
    "activities_persist": 0.48,
    "metrics": 0.54,
    "health_ranges": 0.60,
    "health_daily": 0.78,
    "persist_health": 0.94,
    "done": 1.0,
}


def _format_expiry(ts: float | None) -> str:
    if ts is None:
        return "renouvelé à la demande"
    try:
        expires = dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).astimezone()
        return expires.strftime("%d/%m %H:%M")
    except Exception:
        return "—"


def _render_connect_panel(api: Any, svc: GarminPersonalImportService) -> None:
    st.caption(
        "Intégration expérimentale basée sur la **Garmin Connect Personal API officielle** "
        "(lecture seule, sans mot de passe ni MFA, 26 endpoints : activités + fichiers FIT originaux + "
        "sommeil, HRV, Body Battery, VO2max, zones FC, poids, stress, SpO2…)."
    )

    with st.container(border=True):
        st.markdown("**Étape 1 — Générer votre clé personnelle sur Garmin Connect**")
        c_info, c_link = st.columns([2.2, 1.3])
        c_info.caption(
            "Ouvrez Garmin Connect → *Settings → Personal API token*, choisissez une durée "
            "(30 à 365 j) et copiez la clé (affichée une seule fois)."
        )
        c_link.link_button(
            "🔑 Créer ma clé Garmin",
            PERSONAL_API_PORTAL_URLS["garmin.com"],
            width="stretch",
        )

        st.markdown("**Étape 2 — Coller la clé (connexion instantanée)**")
        with st.form("mod_garmin_personal_connect_form", clear_on_submit=True):
            c_key, c_dom = st.columns([3, 1])
            api_key = c_key.text_input(
                "Clé Personal API Garmin",
                type="password",
                placeholder="Collez votre clé Personal API ici",
            )
            domain = c_dom.selectbox("Domaine", ["garmin.com", "garmin.cn"], index=0)
            submitted = st.form_submit_button(
                "✅ Connecter & vérifier la clé",
                type="primary",
                width="stretch",
            )

    if submitted:
        try:
            with api.telemetry.measure(
                "garmin_personal.connect",
                "connect",
                module_id="integrations_garmin",
                metadata={"domain": domain},
            ):
                with st.spinner("Vérification de la clé auprès de Garmin Personal API..."):
                    info = svc.connect(api_key, domain=domain)
            who = info.display_name or info.key_hint
            st.success(f"Garmin Personal API connectée ({who} · `{info.domain}`).")
            st.rerun()
        except Exception as exc:
            st.error(f"Connexion Personal API impossible : {exc}")


def _render_proposals(api: Any, athlete_id: str) -> None:
    meta_svc = ActivityMetadataService(api.store)
    pending_list = meta_svc.list_pending_proposals(athlete_id)
    if not pending_list:
        return
    st.markdown(f"##### 🔔 Modifications Garmin proposées ({len(pending_list)})")
    for prop in pending_list:
        with st.container(border=True):
            if prop.proposed_name is not None:
                st.markdown(
                    f"**Activité `{prop.activity_id}`** — Titre : "
                    f"« {prop.current_name or '—'} » → **{prop.proposed_name}**"
                )
            if prop.proposed_description is not None:
                st.markdown(f"**Description** : « {prop.current_description or '—'} » → {prop.proposed_description}")
            b_ok, b_no = st.columns(2)
            if b_ok.button(
                "✅ Appliquer",
                key=f"garmin_personal_prop_ok_{prop.activity_id}",
                type="primary",
                width="stretch",
            ):
                meta_svc.accept_proposal(prop.activity_id)
                st.rerun()
            if b_no.button(
                "❌ Garder ma version",
                key=f"garmin_personal_prop_no_{prop.activity_id}",
                width="stretch",
            ):
                meta_svc.dismiss_proposal(prop.activity_id)
                st.rerun()


def _latest_non_null(df: pd.DataFrame, col: str) -> Any:
    if df.empty or col not in df.columns:
        return None
    series = df[col].dropna()
    series = series[series.astype(str).str.strip() != ""]
    return series.iloc[0] if not series.empty else None


def _render_collected_explorer(svc: GarminPersonalImportService, athlete_id: str) -> None:
    manifest = svc.load_last_manifest(athlete_id)
    daily_df = svc.load_daily_wellness(athlete_id)
    saved_datasets = svc.list_saved_datasets(athlete_id)

    if manifest is None and daily_df.empty and not saved_datasets:
        return

    st.divider()
    st.markdown("##### 📦 Données collectées (Personal API)")

    c1, c2, c3, c4, c5 = st.columns(5)
    if manifest:
        c1.metric(
            "Endpoints actifs",
            f"{manifest.get('endpoints_ok', 0)}/{manifest.get('endpoints_total', 26)}",
            help="Nombre d'endpoints ayant renvoyé des données lors de la dernière synchro.",
        )
    else:
        c1.metric("Endpoints actifs", "—")
    c2.metric("Jours santé", int(len(daily_df)))

    last_hrv = _latest_non_null(daily_df, "hrvLastNightAvg")
    c3.metric("Dernière HRV", f"{float(last_hrv):.0f} ms" if last_hrv is not None else "—")

    last_rhr = _latest_non_null(daily_df, "restingHr")
    c4.metric("FC repos", f"{float(last_rhr):.0f} bpm" if last_rhr is not None else "—")

    last_vo2 = _latest_non_null(daily_df, "vo2Max")
    c5.metric("VO2max", f"{float(last_vo2):.1f}" if last_vo2 is not None else "—")

    exp_daily, exp_status, exp_json = st.tabs(
        ["📊 Santé journalière", "🛰️ Statut des 26 endpoints", "🧬 Explorateur JSON brut"]
    )

    with exp_daily:
        if daily_df.empty:
            st.info("Aucune donnée journalière normalisée enregistrée pour le moment.")
        else:
            display_cols = [
                c
                for c in (
                    "date",
                    "steps",
                    "restingHr",
                    "sleepSec",
                    "sleepScore",
                    "hrvLastNightAvg",
                    "hrvStatus",
                    "bodyBatteryMax",
                    "bodyBatteryMin",
                    "avgStress",
                    "vo2Max",
                    "fitnessAge",
                    "weightKg",
                    "hydrationMl",
                    "spo2Avg",
                )
                if c in daily_df.columns
            ]
            preview = daily_df[display_cols].copy()
            if "sleepSec" in preview.columns:
                sleep_h = pd.to_numeric(preview["sleepSec"], errors="coerce") / 3600.0
                preview["sleepSec"] = sleep_h.round(2)
                preview = preview.rename(columns={"sleepSec": "sleepH"})
            st.dataframe(preview, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Exporter le tableau santé (CSV)",
                data=daily_df.to_csv(index=False).encode("utf-8"),
                file_name=f"garmin_personal_daily_{athlete_id}.csv",
                mime="text/csv",
                key="garmin_personal_dl_csv",
            )

    with exp_status:
        endpoints = (manifest or {}).get("endpoints") or []
        if not endpoints:
            st.info("Lancez une synchronisation pour voir le rapport détaillé des 26 endpoints.")
        else:
            http_stats = (manifest or {}).get("http_stats") or {}
            if http_stats:
                wait_txt = (
                    f" · attente 429 : {http_stats.get('total_wait_seconds', 0)} s"
                    if http_stats.get("total_wait_seconds")
                    else ""
                )
                st.caption(
                    f"HTTP : {http_stats.get('total_requests', 0)} requêtes · "
                    f"429 (rate-limit) : {http_stats.get('rate_limit_hits', 0)} · "
                    f"retries : {http_stats.get('retries', 0)}{wait_txt} · "
                    f"codes : {http_stats.get('status_counts', {})}"
                )
            ep_df = pd.DataFrame(endpoints)
            ep_df["statut"] = ep_df["status"].map(lambda s: _STATUS_BADGES.get(str(s), str(s)))
            show_cols = [
                c
                for c in ("category", "label", "statut", "items", "requests_made", "duration_ms", "detail")
                if c in ep_df.columns
            ]
            st.dataframe(
                ep_df[show_cols].rename(
                    columns={
                        "category": "Catégorie",
                        "label": "Endpoint",
                        "statut": "Statut",
                        "items": "Éléments",
                        "requests_made": "Requêtes",
                        "duration_ms": "Durée (ms)",
                        "detail": "Note",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    with exp_json:
        if not saved_datasets:
            st.info("Aucun dataset JSON brut sauvegardé.")
        else:
            col_sel, col_dl = st.columns([2.2, 1.3])
            selected_ds = col_sel.selectbox(
                "Dataset brut sauvegardé",
                options=saved_datasets,
                key="garmin_personal_raw_ds_sel",
            )
            col_dl.download_button(
                "⬇️ Tout télécharger (JSON)",
                data=svc.build_export_bundle_json(athlete_id).encode("utf-8"),
                file_name=f"garmin_personal_snapshot_{athlete_id}.json",
                mime="application/json",
                key="garmin_personal_dl_json",
                width="stretch",
            )
            payload = svc.load_raw_dataset(athlete_id, selected_ds)
            if isinstance(payload, list) and len(payload) > 10:
                st.caption(f"Aperçu des 10 premiers éléments sur {len(payload)} enregistrés.")
                st.json(payload[:10], expanded=1)
            else:
                st.json(payload, expanded=1)


def render_garmin_personal_api_panel(api: Any, athlete_id: str) -> None:
    """Render the alternative Garmin Connect Personal API (test) panel."""
    svc = GarminPersonalImportService(storage=api.store, config=api.config)

    if not svc.has_encryption_key and not svc.is_connected:
        st.warning("Définissez `ENCRYPTION_KEY` dans `.env` pour chiffrer votre clé Garmin Personal API.")
        st.code(
            'python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"',
            language="bash",
        )
        return

    conn = svc.connection_info()
    if not conn.connected:
        _render_connect_panel(api, svc)
        _render_collected_explorer(svc, athlete_id)
        return

    who = conn.display_name or conn.key_hint or "Compte Garmin"
    exp_txt = _format_expiry(conn.token_expires_at)
    src_note = " · via `.env`" if conn.source == "env" else ""
    st.success(f"Connecté à **Garmin Personal API** ({who} · `{conn.domain}` · JWT valide jusqu'à {exp_txt}{src_note})")

    c_days, c_sync, c_test, c_disc = st.columns([1.1, 2.3, 1.0, 1.0])
    days = int(
        c_days.number_input(
            "Période (jours)",
            min_value=1,
            max_value=365,
            value=14,
            key="mod_garmin_personal_days",
        )
    )
    do_sync = c_sync.button(
        f"🚀 Tout synchroniser ({days} j)",
        type="primary",
        key="mod_garmin_personal_sync",
        width="stretch",
    )
    do_test = c_test.button("🔍 Tester", key="mod_garmin_personal_test", width="stretch")
    do_disc = c_disc.button(
        "Déconnecter",
        key="mod_garmin_personal_disconnect",
        disabled=(conn.source == "env"),
        help="Supprime la clé chiffrée locale."
        if conn.source != "env"
        else "Clé fournie via GARMIN_PERSONAL_API_KEY dans .env.",
        width="stretch",
    )

    disabled_endpoints = svc.load_disabled_endpoints()
    active_count = len(ENDPOINT_CATALOG) - len(disabled_endpoints)

    with st.expander(
        f"⚙️ Options & sélection des endpoints ({active_count}/{len(ENDPOINT_CATALOG)} actifs)",
        expanded=False,
    ):
        o1, o2, o3 = st.columns(3)
        inc_acts = o1.checkbox("Activités + FIT + séances", value=True, key="gp_opt_acts")
        inc_ranges = o2.checkbox("Santé & biométrie (plages)", value=True, key="gp_opt_ranges")
        inc_daily = o3.checkbox("Détails / jour", value=True, key="gp_opt_daily")
        default_detail = min(days, DEFAULT_DETAIL_DAYS_CAP)
        detail_days = int(
            st.slider(
                "Profondeur des endpoints jour par jour (sommeil, FC intraday, HRV, SpO2, âge physio…)",
                min_value=1,
                max_value=max(1, days),
                value=default_detail,
                disabled=not inc_daily,
                key="gp_opt_detail_days",
                help="Limiter à 14–31 jours évite d'atteindre les rate limits Garmin sur une longue période.",
            )
        )

        st.divider()
        st.markdown("**Opt-in / Opt-out par endpoint** *(sauvegardé automatiquement)*")
        p_rec, p_all, _ = st.columns([1.4, 1.2, 2.0])
        if p_rec.button("Défaut recommandé (22/26)", key="gp_preset_rec", width="stretch"):
            svc.save_disabled_endpoints(DEFAULT_DISABLED_ENDPOINTS)
            for spec in ENDPOINT_CATALOG:
                st.session_state[f"gp_ep_{spec['id']}"] = spec["id"] not in DEFAULT_DISABLED_ENDPOINTS
            st.rerun()
        if p_all.button("Tout activer (26/26)", key="gp_preset_all", width="stretch"):
            svc.save_disabled_endpoints(())
            for spec in ENDPOINT_CATALOG:
                st.session_state[f"gp_ep_{spec['id']}"] = True
            st.rerun()

        by_cat: dict[str, list[dict[str, str]]] = {}
        for spec in ENDPOINT_CATALOG:
            by_cat.setdefault(spec["category"], []).append(spec)

        new_disabled: set[str] = set()
        for cat, specs in by_cat.items():
            st.caption(f"**{cat}**")
            cols = st.columns(3)
            for idx, spec in enumerate(specs):
                ep_id = spec["id"]
                checked = cols[idx % 3].checkbox(
                    spec["label"],
                    value=(ep_id not in disabled_endpoints),
                    key=f"gp_ep_{ep_id}",
                    help=spec["path"],
                )
                if not checked:
                    new_disabled.add(ep_id)

        if new_disabled != disabled_endpoints:
            disabled_endpoints = svc.save_disabled_endpoints(new_disabled)

    if do_test:
        try:
            with st.spinner("Test de la clé Garmin Personal API..."):
                res = svc.test_connection()
            who_live = res.get("display_name") or who
            st.info(
                f"✅ Connexion opérationnelle ({who_live}) — latence {res['latency_ms']} ms · "
                f"JWT valide jusqu'à {_format_expiry(res.get('token_expires_at'))}."
            )
        except Exception as exc:
            st.error(f"Échec du test de connexion : {exc}")

    if do_disc:
        svc.disconnect()
        api.telemetry.track(
            "garmin_personal.disconnect",
            "disconnect",
            module_id="integrations_garmin",
            athlete_id=athlete_id,
        )
        st.toast("Clé Garmin Personal API supprimée.")
        st.rerun()

    if do_sync:
        try:
            with api.telemetry.measure(
                "garmin_personal.sync_all",
                "sync",
                module_id="integrations_garmin",
                athlete_id=athlete_id,
                metadata={
                    "days": days,
                    "include_activities": inc_acts,
                    "include_health_ranges": inc_ranges,
                    "include_daily_details": inc_daily,
                },
            ) as meta:
                with st.status("Synchronisation complète Garmin Personal API...", expanded=True) as status:
                    bar = st.progress(0.0)
                    txt = st.empty()
                    last_frac = [0.0]

                    def _cb(done: int, tot: int, stage: str, detail: str) -> None:
                        if stage == "rate_limit":
                            txt.text(detail)
                            return
                        base = _STAGE_PROGRESS.get(stage, 0.5)
                        if stage in ("activities_fetch", "health_ranges", "health_daily") and tot > 0:
                            span = {"activities_fetch": 0.26, "health_ranges": 0.16, "health_daily": 0.14}[stage]
                            frac = base + span * (done / max(tot, 1))
                        else:
                            frac = base
                        last_frac[0] = min(max(frac, 0.0), 1.0)
                        bar.progress(last_frac[0])
                        suffix = f" ({done}/{tot})" if tot > 1 else ""
                        txt.text(f"{detail}{suffix}")

                    summary = svc.sync_all(
                        athlete_id,
                        days=days,
                        include_activities=inc_acts,
                        include_health_ranges=inc_ranges,
                        include_daily_details=inc_daily,
                        daily_detail_days=detail_days,
                        disabled_endpoints=disabled_endpoints,
                        progress_callback=_cb,
                    )
                    total_s = round(float(summary.get("total_ms", 0.0)) / 1000.0, 2)
                    status.update(
                        label=(
                            f"Synchronisation Personal API terminée en {total_s} s "
                            f"({summary['endpoints_ok']}/{summary['endpoints_total']} endpoints actifs)"
                        ),
                        state="complete",
                    )

                act_stats = summary.get("activities") or {}
                imported = act_stats.get("imported_ids") or []
                dups = len(act_stats.get("duplicate_ids") or [])
                props = len(act_stats.get("remote_proposal_ids") or [])
                meta["imported"] = len(imported)
                meta["endpoints_ok"] = summary["endpoints_ok"]
                meta["daily_rows_upserted"] = summary["daily_rows_upserted"]

            # Known activities completed by a FIT file also need new climbs and route fingerprints
            touched = [*imported, *(act_stats.get("merged_ids") or [])]
            if touched:
                api.events.publish(
                    ActivitiesImported(
                        athlete_id=athlete_id,
                        activity_ids=tuple(touched),
                        source="garmin_personal_api",
                    )
                )
                st.cache_data.clear()

            parts = [
                f"{len(imported)} nouvelle(s) activité(s)",
                f"{act_stats.get('fit_files_saved', 0)} fichier(s) FIT",
                f"{summary['daily_rows_upserted']} jour(s) santé",
                f"{summary['endpoints_ok']}/{summary['endpoints_total']} endpoints OK",
            ]
            if dups:
                parts.append(f"{dups} doublon(s) évité(s)")
            if props:
                parts.append(f"{props} proposition(s) titre/description")
            st.success("Synchronisation terminée : " + " · ".join(parts) + ".")
            if summary.get("endpoints_error", 0) > 0:
                st.warning(
                    f"{summary['endpoints_error']} endpoint(s) ont renvoyé une erreur — "
                    "consultez l'onglet « Statut des 26 endpoints » ci-dessous."
                )
        except Exception as exc:
            st.error(f"La synchronisation Garmin Personal API a échoué : {exc}")

    _render_proposals(api, athlete_id)
    _render_collected_explorer(svc, athlete_id)
