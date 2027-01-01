# Pluggable Modules

Each module under `modules/<id>/` is self-contained, declares a `MANIFEST` in `manifest.py`, and can be toggled on/off at runtime in **Settings → Modules**.

## Invariants (enforced by `tests/test_architecture_and_parity.py`)

- Modules import ONLY `core.*` (plus shared domain services/utils) — NEVER another `modules/<other>` unless listed in `manifest.depends_on`.
- Cross-module UI extensions use **UI Slots** (`activities.footer`, `activity.detail.actions`, `activity.detail.tabs`, `dashboard.tabs`, `analytics.sections`, `settings.integrations`).
- Cross-module side effects use **`core.events.EventBus`** (`ActivitiesImported`, `MetricsRecomputed`, `PlannedSessionChanged`).
- Visualization uses **Apache ECharts** (`core/ui/echarts.py`) + **PyDeck** (zero Altair/Matplotlib/Plotly).
- Every page file stays under **250 lines**.

## Modules

| Module | Category | Pages | Slots / Hooks |
|--------|----------|-------|---------------|
| `activities` | `core_view` | Activities, Activity | Hosts `activities.footer`, `activity.detail.actions`, `activity.detail.tabs` |
| `dashboard` | `core_view` | Dashboard | Hosts `dashboard.tabs` |
| `analytics` | `core_view` | Analytics | Hosts `analytics.sections` |
| `planner` | `coaching` | Planner, Session, Session Creator | Injects unlinked sessions, link action, interval comparison tab |
| `race_pacing` | `coaching` | Race Pacing | Injects Replan action, Pacing comparison tab |
| `hr_zones` | `analysis` | — | Injects HR Zones tabs/section + `MetricsRecomputed` hook |
| `speed_profile` | `analysis` | — | Injects Speed Profile & HRR tabs + `MetricsRecomputed` hook |
| `climbs` | `analysis` | Montées | Climb/descent prominence segmentation (`m+/h`, `m-/h`), uphill VMA, cycling power records, per-sport ranking & exclusions; injects `activity.detail.tabs` + hooks |
| `similar_activities` | `analysis` | Similaires | Geo route fingerprinting (Chamfer/corridor) + terrain/effort matching + longitudinal progression (`EF`, `Iso-FC`, `Pa:HR`, Theil-Sen); injects `activity.detail.tabs` + hook |
| `integrations_strava` | `integration` | — | Injects Strava archive & API sync into `settings.integrations` |
| `integrations_garmin` | `integration` | — | Injects Garmin archive & API sync into `settings.integrations` |

## Climbs power

- `climbs/power.py` estimates outdoor cycling crank work from time, elevation, distance and bike setup. Never use device watts or cached `wKgEst`.
- Exclude identified assisted, indoor and virtual rides. Split before smoothing at gaps over 30 s and inconsistent elevation jumps.
- `climbs/power_ui.py` caches by store, trace version, selection and bike model.
- `climbs/uncertainty.py` simulates record selection and parameter sensitivity. See `docs/climb_power.md` and `scripts/audit_climb_power.py`.
