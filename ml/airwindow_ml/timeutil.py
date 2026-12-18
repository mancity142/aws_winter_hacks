"""UTC timestamp helpers shared by all Member B modules."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

ISO_Z_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def to_utc(ts: str | datetime | date | pd.Timestamp) -> pd.Timestamp:
    """Convert any timestamp-like value to a timezone-aware UTC pandas Timestamp."""
    value = pd.Timestamp(ts)
    if value.tzinfo is None:
        return value.tz_localize("UTC")
    return value.tz_convert("UTC")


def iso_z(ts: str | datetime | pd.Timestamp) -> str:
    """Format a timestamp as an ISO 8601 UTC string with a trailing Z."""
    return to_utc(ts).strftime(ISO_Z_FORMAT)


def parse_iso(ts: str) -> pd.Timestamp:
    """Parse an ISO 8601 timestamp and return it in UTC."""
    return to_utc(str(ts).replace("Z", "+00:00"))


def hour_floor(ts: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Round a timestamp down to the start of its UTC hour."""
    return to_utc(ts).floor("h")


def iso_series(series: pd.Series) -> pd.Series:
    """Format a Series of timestamps as ISO 8601 UTC strings."""
    return pd.to_datetime(series, utc=True).dt.strftime(ISO_Z_FORMAT)


def date_range_hourly(start: str | datetime, end: str | datetime) -> pd.DatetimeIndex:
    """Return a complete hourly UTC index inclusive of both ends."""
    return pd.date_range(to_utc(start).floor("h"), to_utc(end).floor("h"), freq="h", tz="UTC")
