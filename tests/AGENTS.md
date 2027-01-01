# Tests

Pruned, high-signal pytest suite (weighted set cover over mutation kill matrix + architecture/parity/latency/AppTest contract tests).

## Files

| File | Purpose |
|------|---------|
| `conftest.py` | Shared fixtures, portalocker/Babel fakes |
| `test_architecture_and_parity.py` | Core/module isolation, ECharts+LTTB, DuckDB+Parquet migration/parity/latency, AppTest boot, live slot/chart contract |
| `test_analytics_service.py` | Analytics weekly/daily & category breakdown invariants |
| `test_performance_analytics.py` | Reusable physiological analytics helpers |
| `test_csv_storage.py` | CsvStorage & dtype-safe upsert |
| `test_repositories.py` | Repository CRUD invariants |
| `test_config.py` | Environment config & redaction |
| `test_metrics_service.py` | Metrics computation & recomputation pipeline |
| `test_metrics_sport_type.py` | Sport type categorization |
| `test_planner_service.py` | PlannerService duration/distance estimation |
| `test_planner_service_distance_eq.py` | DistanceEq calculation |
| `test_planner_presenter.py` | Planner presenter view-model |
| `test_interval_utils.py` | Interval normalization |
| `test_intervals_thresholds.py` | Threshold-based interval helpers |
| `test_interval_comparison_service.py` | Planned vs actual interval comparison |
| `test_lap_metrics_service.py` | Lap metrics extraction |
| `test_linking_service.py` | Activity ↔ planned session linking |
| `test_session_templates_service.py` | Session template CRUD & apply |
| `test_templates_service.py` | Week template save/apply |
| `test_activity_feed_service.py` | Activity feed filtering & sorting |
| `test_activity_detail_service.py` | Activity detail loading & map fallback |
| `test_pacer_service.py` | Race pacing segmentation & actual-pace replan |
| `test_gpx_parser.py` | GPX trkpt/rtept parsing |
| `test_gpx_export.py` | GPX 1.1 export |
| `test_hr_zones_service.py` | GMM HR zones & border evolution |
| `test_hr_cluster.py` | HR/speed cluster analysis |
| `test_climbs_module.py` | Climb segmentation, ranking, cycling physics, sport isolation, trace gaps and simulated records |
| `test_speed_profile_service.py` | Minetti speed profile computation |
| `test_strava_service.py` | Strava OAuth Fernet token encryption & sync |
| `test_strava_archive_service.py` | Strava GDPR ZIP merge-safe import |
| `test_garmin_import_api.py` | Garmin Connect API sync & Fernet token store |
| `test_garmin_archive_service.py` | Garmin GDPR / FIT ZIP merge-safe import |
| `test_series_filters.py` | Timeseries outlier filtering |
| `test_time_ids.py` | Timezone & ID helpers |
| `test_storage_integrity.py` | Data loss, shuffled points, types, concurrency, repair, laps, duplicates across providers |
| `test_garmin_original_files.py` | FIT laps and series, resumable download, repair, Personal API sync |
| `test_static_guards.py` | Project lints: one rule per past bug, shrinking allowlists, and ruff |
| `test_pages_smoke.py` | Opens every page and every activity tab on a small Garmin + Strava dataset |

## conftest.py

### Fakes
```python
# Portalocker stub (no actual locking in tests)
class _DummyLock:
    def __enter__(self): return self
    def __exit__(self, *_): return False

# Babel stub (simplified formatting)
class _FakeBabelNumbers:
    @staticmethod
    def format_decimal(value, format=None, locale=None):
        # Returns comma-separated string
```

### Key Fixtures
```python
@pytest.fixture
def planner(tmp_path):
    # CsvStorage + ThresholdsRepo with test thresholds
    # Returns PlannerService

@pytest.fixture
def interval_steps_legacy():
    # Legacy repeats format

@pytest.fixture
def interval_steps_loops():
    # Current loops format

@pytest.fixture
def week_sessions(interval_steps_loops):
    # Sample week of sessions
```

## Running Tests

```bash
pytest                    # All tests
pytest tests/test_*.py    # Specific file
pytest -k "test_name"     # By name pattern
pytest -v                 # Verbose output
```

## Test Patterns

### Service Tests
```python
def test_service_method(tmp_path):
    storage = CsvStorage(base_dir=tmp_path)
    service = SomeService(storage)
    result = service.method(...)
    assert result == expected
```

### Repository Tests
```python
def test_repo_crud(tmp_path):
    storage = CsvStorage(base_dir=tmp_path)
    repo = SomeRepo(storage)
    id = repo.create({...})
    item = repo.get(id)
    assert item is not None
```

## Invariants

- **Deterministic**: No network calls, no real time dependencies
- **Isolated**: Use `tmp_path` fixture for file operations
- **Fakes**: Use conftest fakes for portalocker/Babel
- **Coverage**: Focus on domain invariants and edge cases

## Related Files

- `services/`: Services under test
- `persistence/`: Storage under test
- `utils/`: Utilities under test

## Maintaining This File

Update when:
- Adding new test files
- Adding new fixtures
- Changing test patterns
- Adding new fakes
