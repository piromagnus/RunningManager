# AGENTS

Guidelines for AI coding agents working in this repository (Running Manager).

## Project Overview

- Modular Streamlit app for trail running coaching (`core/` + 9 pluggable `modules/` toggleable in Settings)
- Key domains: activities feed & GPX export, dashboard (load, PMC, REDI), analytics, weekly planner & session templates, race pacing, HR zones (GMM), speed profile, Strava & Garmin API/archive import
- Storage: Embedded DuckDB (`data/running_manager.duckdb`) + ZSTD Parquet (`data/parquet/`) with idempotent CSV auto-migration and portable dot-decimal CSV export (excluding secrets)
- Visualization: Apache ECharts (`streamlit-echarts`) with LTTB downsampling + PyDeck maps
- Locale: UI shows fr-FR formatting (decimal comma); portable CSV exports persist with `.`

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (and visual interactive guide [docs/architecture.html](docs/architecture.html)) for the full modular architecture, slots, events, storage, and benchmarks. See `.taskmaster/docs/prd.txt` for original product requirements.

## Directory Navigation

| Directory | Purpose | See |
|-----------|---------|-----|
| `core/` | CoreAPI, DuckDB/Parquet store, EventBus, ModuleRegistry, UI/ECharts kit, core pages | [core/AGENTS.md](core/AGENTS.md) |
| `modules/` | 9 pluggable feature modules (each with `manifest.py`, pages, slots, hooks) | [modules/AGENTS.md](modules/AGENTS.md) |
| `data/` | DuckDB database, Parquet ZSTD datasets, and legacy/portable CSVs | [data/AGENTS.md](data/AGENTS.md) |
| `persistence/` | Repository schemas and legacy CSV storage | [persistence/AGENTS.md](persistence/AGENTS.md) |
| `services/` | Domain computation services | [services/AGENTS.md](services/AGENTS.md) |
| `utils/` | Shared helpers, formatting, GPX parser/exporter | [utils/AGENTS.md](utils/AGENTS.md) |
| `widgets/` | Reusable planner/comparison UI components | [widgets/AGENTS.md](widgets/AGENTS.md) |
| `ui/` | Interval editor widget | [ui/AGENTS.md](ui/AGENTS.md) |
| `tests/` | Pytest suite + architecture/parity/latency contract tests | [tests/AGENTS.md](tests/AGENTS.md) |

## Data Model Overview

```
athlete.csv ──────────────────────────────────────────────────────┐
     │                                                            │
     ├── activities.csv ─── activities_metrics.csv                │
     │        │                    │                              │
     │        └────── links.csv ───┘                              │
     │                    │                                       │
     ├── planned_sessions.csv ─── planned_metrics.csv             │
     │                                                            │
     ├── daily_metrics.csv (acute/chronic windows)                │
     │                                                            │
     ├── weekly_metrics.csv (aggregates)                          │
     │                                                            │
     ├── thresholds.csv (HR/pace zones)                           │
     │                                                            │
     └── settings.csv (distanceEqFactor, bike factors)            │
                                                                  │
session_templates.csv ────────────────────────────────────────────┘
```

### Key Tables

| Table | ID Column | Purpose |
|-------|-----------|---------|
| `activities.csv` | `activityId` | Imported activities (Strava/Garmin) |
| `planned_sessions.csv` | `plannedSessionId` | Coach-planned sessions |
| `links.csv` | `linkId` | Activity ↔ PlannedSession with RPE |
| `activities_metrics.csv` | `activityId` | Per-activity DistEq, TRIMP |
| `daily_metrics.csv` | `dailyId` | Daily aggregates + acute/chronic |
| `weekly_metrics.csv` | `weekStartDate` | Weekly aggregates |

### Session Types

| Type | Description |
|------|-------------|
| `FUNDAMENTAL_ENDURANCE` | Easy runs with pace/hr target |
| `LONG_RUN` | Extended duration runs |
| `INTERVAL_SIMPLE` | Structured intervals (warmup, loops, cooldown) |
| `RACE` | Race sessions |

### Metrics Formulas

- **Distance-equivalent**: `distanceEqKm = distanceKm + ascentM * distanceEqFactor`
- **TRIMP**: HR reserve weighting with exponential factor
- **Training load categories**: `RUN`, `TRAIL_RUN`, `HIKE`, `BACKCOUNTRY_SKI`

## Setup

```bash
# Python 3.11+
uv sync                           # or: uv pip install -r requirements.txt
uv run streamlit run app.py       # Run app
pytest                            # Run tests
```

Environment variables (`.env`):
- `DATA_DIR` (default `./data`)
- `STRAVA_CLIENT_ID`, `STRAVA_CLIENT_SECRET`, `STRAVA_REDIRECT_URI`
- `ENCRYPTION_KEY` (Fernet key for token encryption)
- `MAPBOX_API_KEY` (optional, for maps)

## Commands

| Command | Description |
|---------|-------------|
| `uv run streamlit run app.py` | Run application |
| `pytest` | Run test suite |
| `ruff check .` | Lint code |

## Invariants (must-keep)

### CSV Persistence
- Always write `.` as decimal separator (never locale comma)
- Use `CsvStorage` for all I/O (portalocker locking)
- Headers defined in `persistence/repositories.py`

### Formatting
- Use `utils/formatting.py` for fr-FR display only
- Never mix UI formatting into storage

### Secrets
- Never log raw secrets/tokens
- Use `utils/crypto.encrypt_text/decrypt_text` for token storage
- Use `utils/config.redact()` for logging

### Code Style
- Line length 100
- License header on all Python files:
```python
"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later
"""
```

## Agent Checklist

1. Read relevant AGENTS.md files for context
3. Implement minimally; preserve formatting and headers
4. Add license headers to new Python files
5. Add/adjust tests; run `pytest`

## Maintaining AGENTS.md Files

**Update when:**
- Adding new modules or files
- Changing key function signatures
- Adding new data tables or columns
- Modifying critical invariants
- Solving significant bugs (document pitfalls)
- Adding new features

**What to update:**
- Root `AGENTS.md`: Overall structure, data model, invariants
- Folder `AGENTS.md`: File-specific details, APIs, relationships

**Format rules:**
- Headers + bullets (no paragraphs)
- Tables for structured data
- Code blocks for commands and schemas
- No filler or obvious instructions

## Common Pitfalls

- Writing commas to CSV (must remain `.`)
- Logging raw secrets or storing tokens without `ENCRYPTION_KEY`
- Bypassing locking on CSV writes (always use `CsvStorage`)
- Mixing UI formatting into persistence layer

