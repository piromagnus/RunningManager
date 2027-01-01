"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.ui.echarts import base_option, render_echarts
from modules.climbs.charts import CLIMB_COLOR
from modules.climbs.power import Bike, calculate
from modules.climbs.uncertainty import Scenario, simulate_profile
from utils.formatting import fmt_decimal


@st.cache_data(max_entries=12, show_spinner=False)
def _cached(
    _store: Any,
    directory: str,
    version: int,
    selected: pd.DataFrame,
    bike: Bike,
    scenario: Scenario | None,
):
    def load(aid):
        return _store.read_activity_dataset("timeseries", aid)

    if scenario is None:
        return calculate(selected, load, bike)
    return simulate_profile(selected, load, bike, scenario)


def settings(athlete_id, weight):
    key = f"climbs_mass_{athlete_id}"
    if weight is None:
        st.caption("Poids absent de la fiche. Les 70 kg proposés sont un exemple à remplacer.")
    with st.expander("Hypothèses vélo · modifier les paramètres", expanded=weight is None):
        a, b, c = st.columns(3)
        rider = a.number_input("Cycliste (kg)", 1.0, 300.0, float(weight or 70.0), 0.5, key=key)
        equipment = b.number_input("Vélo et équipement (kg)", 0.0, 100.0, 10.0, 0.5)
        wind = c.number_input(
            "Vent de face (m/s)", -25.0, 25.0, 0.0, 0.5, help="Négatif pour un vent arrière."
        )
        crr = a.number_input("Roulement Crr", 0.001, 0.1, 0.005, 0.001, format="%.3f")
        cda = b.number_input("Surface aérodynamique CdA (m²)", 0.1, 1.5, 0.32, 0.01)
        efficiency = c.number_input("Rendement transmission (%)", 50.0, 100.0, 97.0, 0.5)
        st.caption(
            "Hypothèses communes aux sorties filtrées. Densité de l’air ajustée à l’altitude. "
            "Le vent est relatif au sens de déplacement. Pas de correction pour l’aspiration ou le freinage."
        )
    bike = Bike(rider, equipment, crr, cda, wind, efficiency / 100)
    st.session_state[f"bike_model_{athlete_id}"] = bike
    return bike


def bike_ranking(store, ranking, bike, metric):
    with st.spinner("Calcul du travail mécanique sur les traces vélo…"):
        ranking, records = _cached(
            store, str(store.base_dir), store.data_version("timeseries"), ranking, bike, None
        )
    if metric in ("bikeW", "bikeWkg"):
        ranking = ranking.sort_values(metric, ascending=False, na_position="last").reset_index(
            drop=True
        )
        ranking["rank"] = range(1, len(ranking) + 1)
    return ranking, records


def profile_option(records: pd.DataFrame) -> dict:
    option = base_option(y_name="W/kg", x_name="Durée (min)", legend=False)
    option["xAxis"]["data"] = records.minutes.astype(str).tolist()
    option["xAxis"]["boundaryGap"] = False
    option["series"] = [
        {
            "name": "Puissance au pédalier (W/kg)",
            "type": "line",
            "data": records.bikeWkg.round(2).tolist(),
            "symbolSize": 8,
            "color": CLIMB_COLOR,
            "areaStyle": {"opacity": 0.09},
        }
    ]
    if "lowerBound" in records:
        option["series"][0].pop("areaStyle")
        band = dict(
            type="line",
            stack="range",
            stackStrategy="all",
            symbol="none",
            silent=True,
            lineStyle={"opacity": 0},
            tooltip={"show": False},
        )
        option["series"].extend(
            [
                dict(band, data=records.lowerBound.tolist()),
                dict(
                    band,
                    data=(records.upperBound - records.lowerBound).tolist(),
                    areaStyle={"color": CLIMB_COLOR, "opacity": 0.25},
                ),
            ]
        )
    return option


def render_power(store, ranking, records, bike):
    st.subheader("Profil de puissance record à vélo")
    st.caption(
        f"Puissance nette estimée au pédalier · cycliste {fmt_decimal(bike.rider, 1)} kg · "
        f"matériel {fmt_decimal(bike.equipment, 1)} kg. Gravité, roulement, air, vitesse et transmission. "
        "Aucune puissance de montre utilisée. Vélo virtuel, intérieur et électrique écartés si identifiés."
    )
    st.caption(
        f"Moyenne disponible sur {ranking.bikeW.count()} des {len(ranking)} montées filtrées. "
        "Seules les traces accessibles contribuent au profil. Une montée incomplète peut "
        "fournir un record sur une portion continue."
    )
    if records.empty:
        st.info("Aucune montée vélo exploitable sur au moins une minute.")
        return
    if records.get("isAnomaly", pd.Series(dtype=bool)).any():
        st.warning(
            "Au moins un record provient d’une montée signalée. Vérifiez le filtre des alertes."
        )
    if st.toggle("Simuler l’incertitude · 1 024 tirages", key="climbs_simulate"):
        a, b, c = st.columns(3)
        scenario = Scenario(
            a.number_input("Écart-type altitude (m)", 0.0, 30.0, 2.0, 0.5),
            b.number_input("Écart-type vent (m/s)", 0.0, 10.0, 1.0, 0.5),
            c.number_input("Écart-type poids (kg)", 0.0, 10.0, 0.5, 0.1),
        )
        with st.spinner("Simulation des records sur toutes les fenêtres…"):
            sims = _cached(
                store,
                str(store.base_dir),
                store.data_version("timeseries"),
                ranking.sort_values(["activityId", "segmentId"]),
                bike,
                scenario,
            )
        records = records.merge(sims, on="minutes")
        records["stability"] = [
            ((r.winningIds == r.activityId) & (r.winningSegments == r.segmentId)).mean()
            for r in records.itertuples()
        ]
        st.caption(
            "Bande expérimentale · 95 % centraux des maxima simulés. Écarts-types supplémentaires "
            "de 20 % sur le roulement, 10 % sur le CdA, 1 % sur la distance et 3 m/h sur la dérive. "
            "Stabilité = fréquence de victoire du même segment. Précision terrain non validée."
        )
    render_echarts(profile_option(records), height=295, key="climbs_power_curve")
    st.caption(
        "Meilleure moyenne glissante par durée dans une seule montée du classement. "
        "Les filtres s’appliquent aux montées entières. Altitude lissée, coupure au-delà "
        "de 30 s sans mesure ou en cas de saut d’altitude incohérent avec le GPS."
    )
    table = pd.DataFrame(
        {
            "Durée": records.minutes.map(lambda m: f"{m} min"),
            "W/kg": records.bikeWkg.map(lambda x: fmt_decimal(x, 2)),
        }
    )
    table["Watts"] = records.bikeW.map(lambda v: fmt_decimal(v, 0))
    if "lowerBound" in records:
        table["95 % simulés (W/kg)"] = [
            f"{fmt_decimal(a, 2)} – {fmt_decimal(b, 2)}"
            for a, b in zip(records.lowerBound, records.upperBound)
        ]
        table["95 % simulés (W)"] = [
            f"{fmt_decimal(a, 0)} – {fmt_decimal(b, 0)}"
            for a, b in zip(records.lowW, records.highW)
        ]
        table["Stabilité"] = records.stability.map(lambda v: f"{fmt_decimal(v * 100, 1)} %")
    table["Gain net (m)"] = records.riseM.map(lambda x: fmt_decimal(x, 1))
    table["Activité"] = records.get("name", records.activityId)
    table["Date"] = records.get("startTime", pd.Series(dtype=str)).astype(str).str[:10]
    table["Seg"] = records.segmentId
    table["Départ dans la sortie"] = (
        pd.to_timedelta(records.offsetSec.round(), unit="s").astype(str).str.split().str[-1]
    )
    table["Statut"] = [
        "Exclu" if row.isExcluded else "⚠️ À vérifier" if getattr(row, "isAnomaly", False) else ""
        for row in records.itertuples()
    ]
    st.dataframe(table, hide_index=True, width="stretch")
