"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Project lints: each rule forbids a code pattern that caused a real bug in this repository.

Generic rules live in `[tool.ruff.lint]` (pyproject.toml) and run here too, so `pytest` alone is enough.
To see why a rule exists, read its docstring. Allowlists may only shrink.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator

import pytest
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("core", "modules", "persistence", "services", "ui", "utils", "widgets")


@lru_cache(maxsize=1)
def sources() -> dict[str, ast.Module]:
    files = [ROOT / "app.py", *(p for d in SOURCE_DIRS for p in sorted((ROOT / d).rglob("*.py")))]
    return {p.relative_to(ROOT).as_posix(): ast.parse(p.read_text(encoding="utf-8")) for p in files}


def _name(node: ast.expr) -> str:
    """Return the last part of a dotted name: `pd.to_datetime` -> `to_datetime`."""
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _calls(tree: ast.AST, *names: str) -> Iterator[ast.Call]:
    return (n for n in ast.walk(tree) if isinstance(n, ast.Call) and _name(n.func) in names)


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


# --- Rules: (tree) -> line numbers that break the rule ------------------------------


def lenient_dates_without_format(tree: ast.AST) -> list[int]:
    """`to_datetime(errors="coerce")` guesses one format from the first value and turns the others into NaT.

    Garmin and Strava write dates differently, so 449 activities silently lost theirs.
    """
    return [
        c.lineno
        for c in _calls(tree, "to_datetime")
        if isinstance(mode := _keyword(c, "errors"), ast.Constant)
        and mode.value == "coerce"
        and _keyword(c, "format") is None
        and _keyword(c, "unit") is None
    ]


def services_without_storage(tree: ast.AST) -> list[int]:
    """Without `storage`, these services look for CSV files that no longer exist and report "no data"."""
    return [
        c.lineno
        for c in _calls(tree, "TimeseriesService", "SpeedProfileService", "ActivityDatasets")
        if _keyword(c, "storage") is None and len(c.args) < 2
    ]


def label_used_as_position(tree: ast.AST) -> list[int]:
    """`idxmin()` returns a label; `df.index[label]` reads another row as soon as some rows were filtered."""
    return [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Subscript) and _name(n.value) == "index" and any(_calls(n.slice, "idxmin", "idxmax"))
    ]


def nan_hidden_by_or(tree: ast.AST) -> list[int]:
    """`float(x) or default` keeps NaN, because NaN is truthy. Use `safe_float(x, default)`."""
    return [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.BoolOp)
        and isinstance(n.op, ast.Or)
        and any(isinstance(v, ast.Call) and _name(v.func) == "to_numeric" for v in n.values[:-1])
    ]


def unsupported_streamlit_arguments(tree: ast.AST) -> list[int]:
    """Check `st.*` arguments against the installed Streamlit: `pydeck_chart(width="stretch")` crashed every map."""
    bad: list[int] = []
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
            continue
        if not (isinstance(call.func.value, ast.Name) and call.func.value.id == "st"):
            continue
        target = getattr(st, call.func.attr, None)
        if target is None:
            bad.append(call.lineno)
            continue
        if not inspect.isroutine(target) or not inspect.signature(target).parameters:
            continue
        parameters = inspect.signature(target).parameters
        open_ended = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
        for keyword in call.keywords:
            if keyword.arg is None:
                continue
            if keyword.arg not in parameters:
                if not open_ended:
                    bad.append(call.lineno)
                continue
            text = isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str)
            if keyword.arg in {"width", "height"} and text and str(parameters[keyword.arg].annotation) in {
                "int",
                "int | None",
            }:
                bad.append(call.lineno)
    return bad


def raw_json_written_in_place(tree: ast.AST) -> list[int]:
    """A crash in the middle of `json.dump(..., file)` leaves a truncated file. Use `write_json_atomic`."""
    return [
        c.lineno
        for c in ast.walk(tree)
        if isinstance(c, ast.Call)
        and isinstance(c.func, ast.Attribute)
        and c.func.attr == "dump"
        and _name(c.func.value) == "json"
    ]


RULES: dict[Callable[[ast.AST], list[int]], set[str]] = {
    lenient_dates_without_format: set(),
    services_without_storage: {"utils/elevation_preprocessing.py"},  # dead module, imported by nobody
    label_used_as_position: set(),
    nan_hidden_by_or: {"modules/climbs/service.py"},  # hrRest/hrMax
    unsupported_streamlit_arguments: set(),
    raw_json_written_in_place: {"utils/helpers.py"},  # write_json_atomic itself
}


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.__name__)
def test_rule(rule: Callable[[ast.AST], list[int]]) -> None:
    found = [f"{path}:{line}" for path, tree in sources().items() if path not in RULES[rule] for line in rule(tree)]
    assert not found, f"{inspect.getdoc(rule)}\n" + "\n".join(found)


@pytest.mark.parametrize(
    ("rule", "code"),
    [
        (lenient_dates_without_format, "pd.to_datetime(s, errors='coerce')"),
        (services_without_storage, "TimeseriesService(config)"),
        (label_used_as_position, "df.index[d.idxmin()]"),
        (nan_hidden_by_or, "pd.to_numeric(x) or 50.0"),
        (unsupported_streamlit_arguments, "st.pydeck_chart(deck, width='stretch')"),
        (unsupported_streamlit_arguments, "st.button('x', colour='red')"),
        (raw_json_written_in_place, "json.dump(detail, fh)"),
    ],
)
def test_rule_detects_the_original_bug(rule: Callable[[ast.AST], list[int]], code: str) -> None:
    assert rule(ast.parse(code)) == [1]


# --- Ratchets: known leftovers, which may only go down ------------------------------

# Paths to per-activity CSV files. New code uses services/activity_datasets.py, which also reads DuckDB/Parquet.
CSV_PATH_ALLOWANCE = {
    "core/metrics/fast_rebuild.py": 3,  # fallback for data not migrated yet
    "services/dashboard_data_service.py": 6,  # dead module, imported by nobody
    "services/garmin_archive_service.py": 2,
    "services/garmin_import_api.py": 2,
    "services/speed_profile_service.py": 2,
    "services/strava_service.py": 6,
}
CSV_DIR_ATTRS = {"timeseries_dir", "metrics_ts_dir", "laps_dir", "speed_profile_dir"}

# `except Exception: pass/continue`: hides real failures. Log them, or catch the precise error.
SILENT_EXCEPT_ALLOWANCE = {
    "core/api.py": 1,
    "core/ingestion/merge.py": 1,
    "core/metrics/fast_rebuild.py": 2,
    "core/sports.py": 1,
    "core/telemetry.py": 3,
    "modules/climbs/service.py": 5,
    "modules/climbs/slots.py": 1,
    "modules/similar_activities/progression.py": 1,
    "modules/similar_activities/service.py": 2,
    "persistence/csv_storage.py": 1,
    "services/activity_feed_service.py": 1,
    "services/dashboard_data_service.py": 1,
    "services/garmin_archive_service.py": 1,
    "services/garmin_import_api.py": 2,
    "services/hr_zones_service.py": 1,
    "services/pacer/activity_comparison.py": 3,
    "services/planner_service.py": 5,
    "services/strava_service.py": 13,
    "services/templates_service.py": 1,
    "utils/strava_merge.py": 1,
}


def _assert_within(found: Counter[str], allowed: dict[str, int], advice: str) -> None:
    above = {path: f"{n} > {allowed.get(path, 0)}" for path, n in found.items() if n > allowed.get(path, 0)}
    assert not above, f"{advice}: {above}"


def test_no_new_per_activity_csv_path() -> None:
    found: Counter[str] = Counter()
    for path, tree in sources().items():
        if path in {"core/config.py", "utils/config.py", "services/activity_datasets.py"}:
            continue
        found[path] = sum(
            isinstance(n, ast.Attribute) and n.attr in CSV_DIR_ATTRS and _name(n.value) in {"config", "cfg"}
            for n in ast.walk(tree)
        )
    _assert_within(found, CSV_PATH_ALLOWANCE, "Use ActivityDatasets instead of per-activity CSV paths")


def test_no_new_silent_except() -> None:
    found: Counter[str] = Counter()
    for path, tree in sources().items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and (node.type is None or _name(node.type) == "Exception"):
                found[path] += len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Continue))
    _assert_within(found, SILENT_EXCEPT_ALLOWANCE, "Log the error, or catch a precise exception")


def test_only_one_function_replaces_dataset_files() -> None:
    """Two separate merge implementations drifted apart, and one of them dropped pending activities."""
    path = "core/storage/duckdb_store.py"
    allowed = {"_merge_into_parquet", "migrate_from_csv"}  # the second one creates the files the first time
    writers: dict[str, set[str]] = {}
    for name, tree in sources().items():
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef):
                continue
            text = ast.unparse(function)
            replaces = "parquet" in text and any(
                isinstance(c.func, ast.Attribute) and _name(c.func.value) == "os" for c in _calls(function, "replace")
            )
            if replaces or ("DROP TABLE" in text and "delta" in text):
                writers.setdefault(name, set()).add(function.name)
    assert writers == {path: allowed}


# --- Ruff --------------------------------------------------------------------------


@pytest.mark.skipif(importlib.util.find_spec("ruff") is None, reason="ruff is not installed")
def test_ruff() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--no-cache", "app.py", *SOURCE_DIRS, "tests"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
