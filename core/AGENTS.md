# Core Layer

Indispensable foundation of RunningManager. **Invariant**: `core/` MUST NEVER import `modules.*` (enforced by AST test in `tests/test_architecture_and_parity.py`).

## Layout

| Path | Purpose |
|------|---------|
| `core/api.py` | `CoreAPI` façade + process-wide singleton (`get_core_api`, `create_core_api`) |
| `core/config.py` | `.env` configuration loader (`DEFAULT_ANALYTICS_SPORTS`, data dirs) + `redact()` |
| `core/sports.py` | Canonical sport normalization (merges case/spacing/provider aliases), default sports config, filtered-out sports summary, and sport-filtered daily load builder |
| `core/security.py` | Fernet encryption/decryption (`get_fernet`, `encrypt_text`, `decrypt_text`) |
| `core/time.py` | Vectorized UTC timestamp parser, `sort_by_timestamp`, ISO week helpers |
| `core/events.py` | Typed `EventBus` (auto-skips handlers of disabled modules & emits telemetry) |
| `core/telemetry.py` | Dual-sink action logging & usage telemetry (`telemetry_events` in DuckDB + rotated `data/logs/actions.jsonl`, secret redaction, rerun deduplication, used-vs-unused feature catalog) |
| `core/storage/duckdb_store.py` | Embedded `DuckDBStore` + ZSTD Parquet datasets (`_merge_into_parquet` is the only function allowed to replace a dataset file: it keeps pending `_delta_*` rows and row order) + CSV migration & portable export + `module_settings` |
| `core/modules/contract.py` | `ModuleManifest`, `PageSpec`, `SlotContribution`, `EventSubscription` |
| `core/modules/registry.py` | `ModuleRegistry` (toggles, dependencies, pages, UI slots, EventBus hooks) |
| `core/ingestion/` | Shared FIT/GPX/TCX/GZ track parser, merge-safe helpers, cross-provider Garmin/Strava deduplication (`dedup.py`), and activity title/description edit & remote-proposal reconciliation (`metadata.py`) |
| `core/metrics/` | `MetricsEngine` façade, `fast_rebuild.py` (portable `forkserver`/`spawn` single-pass Parquet/GMM cache rebuild with adaptive RAM/CPU budget), `physiological.py` (30 reusable analytics helpers) |
| `core/ui/` | Apache ECharts builders, LTTB downsampling, CSS design system, KPI cards, Slot renderers |
| `core/pages/` | Always-on core pages: `home.py`, `athlete.py`, `settings.py` (with Modules toggle UI) |

## Climb segments

- `metrics/climb_segmentation.py` retains nullable `wKgEst` for schema compatibility. The climbs module computes cycling power from traces and rider settings after segmentation.
