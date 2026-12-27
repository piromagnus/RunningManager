"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Core storage layer backed by DuckDB and ZSTD-compressed Parquet.
"""

from __future__ import annotations

from core.storage.duckdb_store import DuckDBStore

__all__ = ["DuckDBStore"]
