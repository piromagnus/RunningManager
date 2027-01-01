"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Vectorized timestamp parsing, sorting, and ISO week utilities.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Optional, Tuple

import pandas as pd


def parse_timestamp(value: Any) -> pd.Timestamp:
    """Parse a single timestamp scalar into a UTC-normalized pandas Timestamp."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return pd.NaT
        return value.tz_convert("UTC") if value.tzinfo is not None else value.tz_localize("UTC")
    if isinstance(value, dt.datetime):
        ts = pd.Timestamp(value)
        return ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    text = str(value).strip()
    if not text:
        return pd.NaT
    ts = pd.to_datetime(text, utc=True, errors="coerce", format="mixed")
    return ts if pd.notna(ts) else pd.NaT


def parse_timestamps_series(series: pd.Series) -> pd.Series:
    """Vectorized UTC timestamp parser handling mixed ISO/naive/aware strings."""
    if series.empty:
        return pd.Series(dtype="datetime64[ns, UTC]", index=series.index)
    if pd.api.types.is_datetime64_any_dtype(series):
        if getattr(series.dt, "tz", None) is None:
            return series.dt.tz_localize("UTC")
        return series.dt.tz_convert("UTC")
    parsed = pd.to_datetime(series, format="ISO8601", utc=True, errors="coerce")
    # Fallback only for rows that failed strict ISO8601
    missing = parsed.isna() & series.notna() & (series.astype(str).str.strip() != "")
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(series.loc[missing], format="mixed", utc=True, errors="coerce")
    return parsed


def sort_by_timestamp(
    df: pd.DataFrame,
    column: str,
    *,
    ascending: bool = True,
) -> pd.DataFrame:
    """Sort a DataFrame by a potentially mixed naive/aware timestamp column."""
    if df.empty or column not in df.columns:
        return df.copy()
    sort_keys = parse_timestamps_series(df[column])
    order = sort_keys.sort_values(ascending=ascending, na_position="last").index
    return df.loc[order].reset_index(drop=True)


def to_date(value: Any) -> Optional[dt.date]:
    """Convert any date/datetime/ISO string to a Python date."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.date()
    text = str(value).strip()
    if not text:
        return None
    # Fast path for YYYY-MM-DD prefix
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        try:
            return dt.date.fromisoformat(text[:10])
        except ValueError:
            pass
    ts = parse_timestamp(text)
    return None if pd.isna(ts) else ts.date()


def iso_week_start(date_value: dt.date) -> dt.date:
    """Return the Monday of the ISO week containing date_value."""
    return date_value - dt.timedelta(days=date_value.weekday())


def iso_week_end(date_value: dt.date) -> dt.date:
    """Return the Sunday of the ISO week containing date_value."""
    return iso_week_start(date_value) + dt.timedelta(days=6)


def iso_year_week(date_value: dt.date) -> Tuple[int, int]:
    """Return (iso_year, iso_week) tuple."""
    iso = date_value.isocalendar()
    return int(iso.year), int(iso.week)


def week_days(week_start: dt.date) -> list[dt.date]:
    """Return the 7 dates Mon..Sun starting from week_start."""
    return [week_start + dt.timedelta(days=i) for i in range(7)]
