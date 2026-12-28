# RunningManager — Architecture Modulaire (`core/` + `modules/`)

> **Version visuelle interactive** : ouvrez [`docs/architecture.html`](architecture.html) dans un navigateur pour explorer la carte interactive du Core, des 9 modules, des UI Slots, de l'EventBus, du pipeline DuckDB/Parquet et des benchmarks.

---

## 1. Vue d'ensemble (3 couches strictes)

RunningManager repose sur une architecture **Core + Modules Pluggables** avec isolation stricte des dépendances :

- **`app.py` (69 lignes)** : coquille Streamlit minimale qui initialise la session, applique le thème, obtient le singleton `CoreAPI`, construit dynamiquement `st.navigation` à partir des modules actifs, et exécute la page courante.
- **`core/`** : socle indispensable et toujours actif — façade `CoreAPI`, stockage `DuckDBStore` + Parquet ZSTD, bus d'événements typé `EventBus`, `ModuleRegistry`, ingestion multi-formats, moteur de métriques + reconstruction parallèle portable, kit UI Apache ECharts + LTTB, et 3 pages cœur (`Home`, `Athlete`, `Settings`).
- **`modules/`** : **9 modules pluggables** activables/désactivables à chaud dans **Settings → 🧩 Modules**. Un module communique uniquement avec `CoreAPI`, des **UI Slots** déclaratifs et l'**EventBus** (aucune importation directe entre modules).

```mermaid
flowchart TB
    Shell["app.py (Coquille Streamlit - 69 lignes)"]

    subgraph Core["CORE (core/) — Toujours actif, zero import modules.*"]
        API["CoreAPI (Singleton)"]
        Reg["ModuleRegistry (Toggles DuckDB)"]
        Bus["EventBus (Pub/Sub type)"]
        Store["DuckDBStore + Parquet ZSTD"]
        Ing["core/ingestion (FIT, GPX, TCX, GZ)"]
        Met["core/metrics (Fast Rebuild + 30 fonctions physio)"]
        UI["core/ui (ECharts, LTTB, Theme, Slots)"]
        CPages["Pages Core (Home, Athlete, Settings)"]
    end

    subgraph Vues["Modules core_view"]
        M_Dash["dashboard"]
        M_Act["activities"]
        M_Ana["analytics"]
    end

    subgraph Coaching["Modules coaching"]
        M_Plan["planner"]
        M_Pace["race_pacing"]
    end

    subgraph Analyse["Modules analysis"]
        M_HR["hr_zones (GMM)"]
        M_Spd["speed_profile"]
    end

    subgraph Integ["Modules integration"]
        M_Strava["integrations_strava"]
        M_Garmin["integrations_garmin"]
    end

    Shell --> API
    API --> Reg
    API --> Bus
    API --> Store
    API --> CPages

    Vues --> API
    Coaching --> API
    Analyse --> API
    Integ --> API

    Coaching -. "UI Slots" .-> M_Act
    Analyse -. "UI Slots + EventBus" .-> M_Act
    Analyse -. "UI Slots" .-> M_Dash
    M_HR -. "UI Slots" .-> M_Ana
    Integ -. "UI Slots" .-> CPages
```

### Règles d'architecture (vérifiées automatiquement par tests AST)

| Règle | Vérification automatisée |
|-------|--------------------------|
| `core/` n'importe **jamais** `modules.*` | `tests/test_architecture_and_parity.py` (inspection AST) |
| Aucun module n'importe un autre module directement | Contrat `ModuleManifest` (slots + `EventBus`) |
| Désactiver un module coupe ses pages, ses UI Slots **et** ses hooks `EventBus` | `ModuleRegistry` + `EventBus._is_module_enabled` |
| Ajout d'un module sans toucher `app.py`, `Settings`, ni les autres modules | Déclaration dans `modules/<id>/manifest.py` + `modules/__init__.py` |
| Persistance CSV portable en décimales `.` uniquement ; secrets chiffrés Fernet | `core/security.py` + `DuckDBStore.export_portable_csv()` |

---

## 2. Le Core (`core/`)

Le Core rassemble tout ce qui est commun, transversal et indispensable au démarrage de l'application.

| Sous-système | Fichiers clés | Responsabilités & API exposée |
|--------------|---------------|-------------------------------|
| **Façade** | [`core/api.py`](../core/api.py) | `CoreAPI` (`config`, `store`, `events`, `registry`), `get_core_api()` (singleton par `data_dir`), `create_core_api()` (isolé pour tests), `ensure_migrated()`. |
| **Configuration & Sécurité** | [`core/config.py`](../core/config.py), [`core/security.py`](../core/security.py), [`core/time.py`](../core/time.py) | Chargement `.env`, `redact()` pour logs sans secrets, chiffrement/déchiffrement Fernet (`encrypt_text`/`decrypt_text`), parsing UTC vectorisé & `sort_by_timestamp()`. |
| **Stockage** | [`core/storage/duckdb_store.py`](../core/storage/duckdb_store.py) | `DuckDBStore` thread-safe (`RLock` + curseurs dédiés) : 15 tables relationnelles DuckDB, 5 datasets Parquet ZSTD + delta tables, `module_settings`, `_meta_versions`, migration CSV idempotente, export CSV portable sans secrets (`tokens` exclu). |
| **Registre de modules** | [`core/modules/contract.py`](../core/modules/contract.py), [`core/modules/registry.py`](../core/modules/registry.py) | Contrats `ModuleManifest`, `PageSpec`, `SlotContribution`, `EventSubscription`. Persistance des activations dans DuckDB (`module_settings`), résolution de dépendances (`depends_on`), filtrage des pages/slots/hooks actifs. |
| **EventBus** | [`core/events.py`](../core/events.py) | Bus synchrone typé (`DomainEvent`). Ignore automatiquement les handlers des modules désactivés ; isole les exceptions par handler. |
| **Ingestion** | [`core/ingestion/track_parser.py`](../core/ingestion/track_parser.py), [`core/ingestion/merge.py`](../core/ingestion/merge.py) | Parsing unifié FIT / GPX (`trkpt` + fallback `rtept`) / TCX / `.gz`, fusion sans écrasement de données lors des imports archives/API. |
| **Moteur de métriques** | [`core/metrics/__init__.py`](../core/metrics/__init__.py), [`core/metrics/fast_rebuild.py`](../core/metrics/fast_rebuild.py), [`core/metrics/physiological.py`](../core/metrics/physiological.py) | `MetricsEngine` (façade sur `MetricsService`), reconstruction complète multi-cœurs portable (`forkserver`/`spawn` + PyArrow predicate pushdown + EM 1D NumPy), 30 fonctions physiologiques/analytiques réutilisables (PMC, ACWR, REDI, monotonie, découplage aérobie, EF, TRIMP, Minetti, pacing, etc.). |
| **UI & Visualisation** | [`core/ui/echarts.py`](../core/ui/echarts.py), [`core/ui/downsampling.py`](../core/ui/downsampling.py), [`core/ui/components.py`](../core/ui/components.py), [`core/ui/theme.py`](../core/ui/theme.py) | Builders Apache ECharts (`streamlit-echarts`) à légendes scrollables, downsampling LTTB NumPy vectorisé (`lttb_downsample`), thème adaptatif clair/sombre, cartes KPI, et rendu paresseux des slots (`render_slot_tabs` via `st.segmented_control` + `render_slot_sections`). |
| **Pages Core** | [`core/pages/home.py`](../core/pages/home.py), [`core/pages/athlete.py`](../core/pages/athlete.py), [`core/pages/settings.py`](../core/pages/settings.py) | **Home** (accueil, KPIs globaux, cartes d'accès rapide aux modules actifs), **Athlete** (profil, FC repos/max, seuils), **Settings** (onglets **🧩 Modules**, **⚙️ Coach & Données** avec export CSV portable / recalcul métriques, et **🔌 Intégrations** hébergeant le slot `settings.integrations`). |

---

## 3. Catalogue complet des 9 Modules Pluggables (`modules/`)

Chaque module vit dans `modules/<id>/` avec un fichier `manifest.py` déclaratif et zéro dépendance directe vers un autre module (`depends_on = ()` pour tous les modules actuels : chacun peut être désactivé indépendamment sans casser le reste).

| # | Module ID | Catégorie | Pages ajoutées | Slots hébergés | Slots injectés | Hooks EventBus |
|---|-----------|-----------|----------------|----------------|----------------|----------------|
| 1 | `dashboard` | `core_view` | `Dashboard` (`/dashboard`) | `dashboard.tabs` | — | — |
| 2 | `activities` | `core_view` | `Activities` (`/activities`), `Activity` (`/activity`) | `activities.footer`, `activity.detail.actions`, `activity.detail.tabs` | — | — |
| 3 | `analytics` | `core_view` | `Analytics` (`/analytics`) | `analytics.sections` | — | — |
| 4 | `planner` | `coaching` | `Planner` (`/planner`), `Session` (`/session`), `Session Creator` (`/session-creator`) | — | `activities.footer`, `activity.detail.actions`, `activity.detail.tabs` | — |
| 5 | `race_pacing` | `coaching` | `Race Pacing` (`/race-pacing`) | — | `activity.detail.actions`, `activity.detail.tabs` | — |
| 6 | `hr_zones` | `analysis` | *(aucune)* | — | `activity.detail.tabs`, `dashboard.tabs`, `analytics.sections` | `MetricsRecomputed` |
| 7 | `speed_profile` | `analysis` | *(aucune)* | — | `activity.detail.tabs`, `dashboard.tabs` | `MetricsRecomputed` |
| 8 | `integrations_strava` | `integration` | *(aucune)* | — | `settings.integrations` | — |
| 9 | `integrations_garmin` | `integration` | *(aucune)* | — | `settings.integrations` | — |

### Détail des fonctionnalités par module

#### Catégorie `core_view` (Vues principales)

1. **`dashboard` (`modules/dashboard/`)** — *Tableau de bord charge & performance*
   - Page `Dashboard` : sélection d'athlète, filtres temporels et catégories de charge (`RUN`, `TRAIL_RUN`, `HIKE`, `BACKCOUNTRY_SKI`).
   - Courbes ECharts de charge d'entraînement (aiguë 7j / chronique 28j, DistEq, TRIMP), PMC (CTL / ATL / TSB) et REDI.
   - Héberge le slot `dashboard.tabs` (onglets paresseux `st.segmented_control` enrichis par `speed_profile` et `hr_zones`).
   - *Si désactivé* : la page `Dashboard` disparaît de la navigation ; les autres vues et modules restent pleinement fonctionnels.

2. **`activities` (`modules/activities/`)** — *Flux d'activités, détail & export GPX*
   - Page `Activities` : requête SQL DuckDB ultra-rapide (< 10 ms sur 561 activités), barre de recherche texte, 6 sliders dynamiques (distance, D+, durée, DistEq, TRIMP, FC), filtre multi-sports, grille mensuelle 3 colonnes.
   - Page `Activity` (détail) : KPIs, séries temporelles ECharts downsamplées LTTB (vitesse, vitesse-éq Minetti, FC, altitude, pente), carte GPS PyDeck interactive, bouton **Export GPX 1.1**, recalcul ciblé de l'activité (sans cascade).
   - Héberge 3 slots : `activities.footer`, `activity.detail.actions`, `activity.detail.tabs`.
   - *Si désactivé* : les pages `Activities` et `Activity` disparaissent ; les slots injectés dedans sont simplement ignorés.

3. **`analytics` (`modules/analytics/`)** — *Analyses Prévu vs Réalisé & répartition*
   - Page `Analytics` : comparaisons hebdomadaires et journalières Prévu vs Réalisé (temps, distance, DistEq, TRIMP) sur fenêtres glissantes ou plages personnalisées.
   - Graphique empilé par catégorie de sport (lecture native DuckDB).
   - Héberge le slot `analytics.sections` (enrichi par `hr_zones` pour le temps passé par zone).
   - *Si désactivé* : la page `Analytics` est retirée du menu.

#### Catégorie `coaching` (Planification & course)

4. **`planner` (`modules/planner/`)** — *Planification hebdo, modèles & comparaison intervalles*
   - Page `Planner` : vue calendrier hebdomadaire, création/édition de séances (`FUNDAMENTAL_ENDURANCE`, `LONG_RUN`, `INTERVAL_SIMPLE`, `RACE`), totaux planifiés vs réalisés.
   - Page `Session` : vue détaillée d'une séance planifiée, liaison avec une activité réalisée et saisie RPE.
   - Page `Session Creator` : éditeur structuré d'intervalles (échauffement, blocs répétables, récupération, retour au calme) et gestion de modèles réutilisables (`session_templates`).
   - Injecte 3 slots :
     - `activities.footer` (*« Séances planifiées non liées »*)
     - `activity.detail.actions` (*« Associer séance »*)
     - `activity.detail.tabs` (*« ⏱️ Intervalles »* — comparaison cible vs laps réels).
   - *Si désactivé* : l'app passe en mode « suivi / analyse pure » sans calendrier ni widgets de liaison.

5. **`race_pacing` (`modules/race_pacing/`)** — *Planification de course GPX & replanification*
   - Page `Race Pacing` : import GPX (`trkpt` et fallback `rtept`), découpage en segments & ravitaillements, profil d'altitude ECharts coloré par pente, estimation des allures/temps de passage, sauvegarde des plans de course.
   - Injecte 2 slots :
     - `activity.detail.actions` (*« Replanifier »* — envoie l'activité réelle avec son allure historique vers `Race Pacing`)
     - `activity.detail.tabs` (*« ⛰️ Comparaison Pacing »* — deltas temps/allure par segment entre plan et réalisé).
   - *Si désactivé* : la planification course et les actions de replanification disparaissent proprement.

#### Catégorie `analysis` (Modules analytiques sans page dédiée)

6. **`hr_zones` (`modules/hr_zones/`)** — *Zones cardiaques GMM*
   - Modélisation Gaussian Mixture (EM 1D sur histogramme pondéré en NumPy pur, fenêtre glissante 90 jours) pour détecter automatiquement 5 zones cardiaques et suivre l'évolution des frontières.
   - Injecte 3 slots :
     - `activity.detail.tabs` (*« ❤️ Zones HR »* — distribution FC & temps par zone de la sortie)
     - `dashboard.tabs` (*« ❤️ Zones HR »* — évolution temporelle des seuils Z1–Z5)
     - `analytics.sections` (*« Temps passé dans chaque zone HR »* — répartition cumulée).
   - Écoute `MetricsRecomputed` via l'EventBus pour rafraîchir les zones après recalcul.
   - *Si désactivé* : ses 3 vues disparaissent et son hook EventBus n'est plus invoqué.

7. **`speed_profile` (`modules/speed_profile/`)** — *Profil vitesse Minetti & endurance HRR*
   - Calcul des meilleures vitesses-équivalentes (Minetti) sur durées/distances clés, clusters FC/vitesse et régression de l'enveloppe d'endurance HRR vs durée.
   - Injecte 2 slots :
     - `activity.detail.tabs` (*« ⚡ Profil Vitesse »* — courbe de profil vitesse de l'activité)
     - `dashboard.tabs` (*« ⚡ Vitesse & Endurance HRR »* — profil agrégé + régression endurance).
   - Écoute `MetricsRecomputed` via l'EventBus.
   - *Si désactivé* : ses onglets et son hook EventBus sont coupés.

#### Catégorie `integration` (Connecteurs externes)

8. **`integrations_strava` (`modules/integrations_strava/`)** — *Strava OAuth API & archive GDPR*
   - Injecte le panneau **Strava** dans `settings.integrations` : connexion OAuth2 (tokens chiffrés Fernet), synchronisation incrémentale API, import direct d'archive GDPR `.zip` (FIT/GPX/TCX/GZ), et déclenchement de la reconstruction rapide du cache.
   - Publie `ActivitiesImported` sur l'EventBus après import.

9. **`integrations_garmin` (`modules/integrations_garmin/`)** — *Garmin Connect API & archive GDPR/FIT*
   - Injecte le panneau **Garmin Connect** dans `settings.integrations` : authentification Garmin Connect avec stockage chiffré Fernet des tokens, synchronisation API, et import direct d'archive GDPR / dossier FIT `.zip`.
   - Publie `ActivitiesImported` sur l'EventBus après import.

---

## 4. Matrice de câblage : UI Slots & EventBus

### UI Slots (6 points d'extension)

| Nom du Slot | Hôte | Type de rendu | Contributeurs (par `order`) |
|-------------|------|---------------|-----------------------------|
| `dashboard.tabs` | `modules/dashboard/page.py` | `render_slot_tabs` (lazy `st.segmented_control`) | `speed_profile` (20), `hr_zones` (30) |
| `activities.footer` | `modules/activities/page.py` | `render_slot_sections` | `planner` (10) |
| `activity.detail.actions` | `modules/activities/detail_page.py` | Action buttons inline | `planner` (10), `race_pacing` (20) |
| `activity.detail.tabs` | `modules/activities/detail_page.py` | `render_slot_tabs` (lazy `st.segmented_control`) | `race_pacing` (15), `planner` (20), `hr_zones` (30), `speed_profile` (40) |
| `analytics.sections` | `modules/analytics/page.py` | `render_slot_sections` | `hr_zones` (20) |
| `settings.integrations` | `core/pages/settings.py` | `render_slot_sections` | `integrations_strava` (10), `integrations_garmin` (20) |

> **Pourquoi `st.segmented_control` (rendu paresseux) au lieu de `st.tabs` ?**
> Avec `st.tabs`, Streamlit exécute tous les onglets à chaque rerun et monte les iframes ECharts masquées avec une largeur de `0 px`. `render_slot_tabs()` utilise un `st.segmented_control` qui ne calcule et ne rend que l'onglet actif — éliminant les graphes vides et divisant la latence de rendu par le nombre d'onglets.

### Événements typés (`core/events.py`)

| Événement | Payload | Émetteurs typiques | Abonnés actifs |
|-----------|---------|--------------------|----------------|
| `ActivitiesImported` | `athlete_id`, `activity_ids`, `source` | `integrations_strava`, `integrations_garmin` | Disponible pour tout module d'analyse/notification |
| `MetricsRecomputed` | `athlete_id`, `activity_ids` | `MetricsEngine` / `Settings` | `hr_zones.on_metrics_recomputed`, `speed_profile.on_metrics_recomputed` |
| `PlannedSessionChanged` | `athlete_id`, `affected_date` | `planner` | Disponible pour recalibrage charge planifiée |
| `AthleteChanged` | `athlete_id` | `core/pages/athlete.py` | Disponible pour invalidation de caches athlète |

### Flux de bout en bout (Import → Rebuild → UI)

```mermaid
sequenceDiagram
    participant User as Utilisateur
    participant Mod as Module Integration (Strava/Garmin)
    participant Core as CoreAPI / DuckDBStore
    participant Rebuild as FastRebuild (forkserver/spawn)
    participant Bus as EventBus
    participant Ana as Modules Analysis (hr_zones, speed_profile)

    User->>Mod: Sync API ou import ZIP GDPR
    Mod->>Core: Parse FIT/GPX/TCX + ecriture DuckDB et Parquet
    Mod->>Bus: publish(ActivitiesImported)
    Core->>Rebuild: Recalcul cible (mono-activite) ou rebuild complet
    Rebuild->>Core: Ecriture atomique Parquet ZSTD + tables agregees
    Core->>Bus: publish(MetricsRecomputed)
    Bus->>Ana: Dispatch uniquement aux modules actives
    User->>Core: Ouvre Dashboard / Activities / Activity
    Core-->>User: Requete SQL DuckDB (< 10 ms) + ECharts LTTB (<= 1500 pts)
```

---

## 5. Architecture Données, Calcul & Visualisation

### 5.1 Stockage hybride DuckDB + Parquet ZSTD (`core/storage/duckdb_store.py`)

Les milliers de fichiers CSV fragmentés (`3 827` fichiers, `258 Mo`) sont remplacés par un moteur embarqué à deux niveaux dans `data/` :

| Couche | Emplacement | Contenu | Rôle |
|--------|-------------|---------|------|
| **Base relationnelle ACID** | `data/running_manager.duckdb` | 15 tables métier (`athlete`, `settings`, `tokens`, `thresholds`, `activities`, `activities_metrics`, `daily_metrics`, `weekly_metrics`, `planned_sessions`, `planned_metrics`, `links`, `templates`, `session_templates`, `races`, `race_pacing_link`) + `_meta_versions` + `module_settings` + 5 tables delta (`_delta_*`) | Requêtes SQL instantanées, écritures incrémentales rapides, activation des modules. |
| **Datasets colonnaires triés** | `data/parquet/*.parquet` | 5 fichiers Parquet compressés ZSTD triés par `activityId` : `timeseries.parquet`, `metrics_ts.parquet`, `laps.parquet`, `hr_zones.parquet`, `speed_profil.parquet` | Scans analytiques ultra-rapides avec *predicate pushdown* PyArrow sur `activityId` (zone maps min/max). |
| **Compatibilité CSV** | Migration auto + Export portable | Migration idempotente au premier démarrage (lecture seule sur les anciens CSV) ; export ZIP/dossier CSV en décimales `.` excluant `tokens`. | Zéro verrouillage propriétaire ; sauvegarde et partage sans fuite de secrets. |

### 5.2 Pipeline de reconstruction parallèle portable (`core/metrics/fast_rebuild.py`)

Pour reconstruire l'ensemble du cache (561 activités) en ~6 secondes sans jamais risquer de deadlock avec les threads internes de Streamlit ou DuckDB :

1. **Méthode multiprocessing portable et thread-safe** :
   - `forkserver` sur Linux / macOS (processus serveur propre lancé avant les threads applicatifs, **zéro** `DeprecationWarning` Python 3.12+ et zéro risque de deadlock DuckDB/Streamlit).
   - `spawn` sur Windows (même worker unifié).
   - Repli automatique séquentiel si `< 8` activités, `<= 2` cœurs, ou environnement restreint.
2. **Budget adaptatif CPU & RAM** :
   - `workers = min(max(1, cpu_count - 1), 8)` plafonné selon la RAM disponible (`~0,75 Go` par worker).
   - `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1` + `threadpool_limits(1)` dans chaque worker pour éviter toute sur-souscription BLAS/OpenMP.
3. **Lecture ciblée PyArrow + calcul mono-passe** :
   - Chaque worker lit uniquement son lot d'`activityId` dans `timeseries.parquet` via `pq.read_table(..., filters=[("activityId", "in", wanted)])` + `pc.run_end_encode`.
   - En **un seul passage vectorisé NumPy/SciPy**, il produit `metrics_ts` (Minetti, Haversine, filtre Hampel 2D), `speed_profil` (fenêtres glissantes O(N) par sommes préfixes), la descente (vélo/ski), et le vecteur FC compressé.
   - Les shards Parquet ZSTD-1 sont fusionnés de manière déterministe en préservant l'ordre des points (`_row_seq`).
4. **Zones HR (GMM) sans sklearn** :
   - Algorithme EM 1D en NumPy pur sur histogramme pondéré de FC (entiers 30–230 bpm) + fenêtre glissante 90 jours en O(1) amorti.
5. **Recalcul mono-activité sans cascade** :
   - Recalculer une activité unique lit uniquement sa série Parquet, préserve les colonnes `hrZone_*` des autres activités et borne la mise à jour aux jours/semaines impactés (pas de cascade historique).

### 5.3 Visualisation (`core/ui/`)

- **Apache ECharts (`streamlit-echarts`)** : remplace Altair, Matplotlib et Plotly (supprimés des dépendances). Rendu Canvas GPU fluide, zoom/brush natif, info-bulles synchronisées, légendes scrollables, adaptation thème clair/sombre.
- **Downsampling LTTB vectorisé** (`core/ui/downsampling.py`) : ramène automatiquement toute série temporelle à `<= 1 500` points tout en préservant les pics/creux visuels.
- **Cartes GPS PyDeck** : rendu WebGL des traces GPS colorées par allure/pente.

---

## 6. Benchmarks mesurés (Avant → Après)

Mesures réelles sur l'historique complet de **561 activités** (`data/`) :

| Opération | Avant (CSV + Altair/Plotly) | Après (DuckDB + Parquet + Fast Rebuild) | Gain |
|-----------|-----------------------------|-----------------------------------------|------|
| Chargement flux `Activities` (561 sorties) | `1 184 ms` | `9,78 ms` | **121x** |
| Lecture séries temporelles (50 activités, 84 214 pts) | `937,6 ms` | `45,10 ms` | **20,8x** |
| Empreinte disque `data/` | `258 Mo` (3 827 CSV) | `72,85 Mo` (DuckDB + Parquet ZSTD) | **-71,8 %** |
| Reconstruction complète du cache (561 activités) | `~10 min` (`~1 100 ms/act`) | `5,98 s` (`10,65 ms/act`, 8 workers `forkserver`) | **103,3x** |
| Recalcul 1 activité récente | `1 646 ms` | `169 ms` | **9,7x** |
| Recalcul 1 activité ancienne (avr. 2024) | `169 s` (cascade complète) | `226 ms` (zéro cascade) | **747x** |
| Suite de tests (`pytest`) | `135` tests (`49,17 s`) | `45` tests ciblés (`~22 s`, dont 37 unitaires en `0,73 s`) | **100 % des kills de mutation conservés** |

> **Parité numérique vérifiée** (`tests/test_architecture_and_parity.py`) :
> `distanceKm`, `distanceEqKm`, `trimp`, `daily_metrics`, `weekly_metrics` : écart max `<= 1,79e-16` ; `speed_profil` & `metrics_ts` : `<= 1e-6` ; EM 1D pondéré : log-vraisemblance `-4,64028` vs sklearn `-4,64361` (`+0,00333`).

---

## 7. Ajouter un nouveau module (Guide développeur & agents IA)

Pour créer un 10e module (ex. `modules/shoes/`) **sans modifier** `app.py`, `Settings`, ni aucun autre module :

1. Créer le package `modules/shoes/` avec son `manifest.py` (en-tête licence GPL-3.0-or-later obligatoire) :

```python
"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from core.events import ActivitiesImported
from core.modules.contract import EventSubscription, ModuleManifest, PageSpec, SlotContribution
from modules.shoes.page import render_shoes_page
from modules.shoes.slots import on_activities_imported, render_activity_shoe_badge

MANIFEST = ModuleManifest(
    id="shoes",
    name="Shoes & Gear",
    description="Suivi du kilométrage des chaussures et alertes d'usure.",
    category="coaching",  # core_view | coaching | analysis | integration
    icon="👟",
    default_enabled=True,
    depends_on=(),
    pages=(
        PageSpec(
            page_id="shoes",
            title="Shoes",
            icon="👟",
            url_path="shoes",
            render=render_shoes_page,
        ),
    ),
    slots=(
        SlotContribution(
            slot="activity.detail.actions",
            title="Chaussure",
            order=30,
            render=render_activity_shoe_badge,
        ),
    ),
    hooks=(
        EventSubscription(
            event_type=ActivitiesImported,
            handler=on_activities_imported,
        ),
    ),
)
```

2. Ajouter `MANIFEST` dans [`modules/__init__.py`](../modules/__init__.py) (`all_module_manifests()`).
3. Vérifier les contrats d'architecture, le lint et les tests :

```bash
uv run ruff check app.py core/ modules/ tests/
uv run pytest -q
```

Le module apparaît automatiquement dans la barre de navigation, dans **Home**, dans **Settings → 🧩 Modules** (avec interrupteur ON/OFF persisté dans DuckDB), dans les UI Slots ciblés et sur l'EventBus.

---

## 8. Références rapides (Navigation pour agents IA)

| Fichier | Rôle |
|---------|------|
| [`AGENTS.md`](../AGENTS.md) | Règles globales du dépôt, invariants et commandes |
| [`core/AGENTS.md`](../core/AGENTS.md) | Carte interne de `core/` |
| [`modules/AGENTS.md`](../modules/AGENTS.md) | Conventions et contrats des modules |
| [`tests/test_architecture_and_parity.py`](../tests/test_architecture_and_parity.py) | Garde-fous AST, toggles modules, parité numérique et budget de latence |
| [`docs/architecture.html`](architecture.html) | Version visuelle interactive (offline, zéro dépendance externe) |
