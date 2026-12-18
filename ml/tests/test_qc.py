"""Tests for B2 quality-control rules."""

from __future__ import annotations

import pandas as pd

from airwindow_ml.qc import QcParams, annotate_readings, check_reading


def test_clean_reading_passes():
    result = check_reading(120.0, history=[110.0, 115.0, 118.0], neighbours=[119.0, 121.0, 118.0])
    assert result.passed
    assert result.flags == ()
    assert result.quality == 1.0
    assert result.usable


def test_invalid_values_are_fatal():
    for bad in (None, float("nan"), float("inf")):
        result = check_reading(bad)
        assert "invalid_value" in result.flags
        assert result.quality == 0.0
        assert not result.usable


def test_range_check():
    params = QcParams(pm25_min=0.0, pm25_max=1000.0)
    assert check_reading(-12.0, params=params).flags == ("out_of_range",)
    assert check_reading(1800.0, params=params).flags == ("out_of_range",)
    assert not check_reading(1800.0, params=params).usable
    assert check_reading(0.0, params=params).passed
    assert check_reading(1000.0, params=params).passed


def test_stuck_sensor_needs_full_window():
    params = QcParams(stuck_window=6)
    four_previous = [142.0] * 4  # four previous + current = 5 identical values < 6
    assert "stuck_sensor" not in check_reading(142.0, history=four_previous, params=params).flags
    five_previous = [142.0] * 5
    stalled = check_reading(142.0, history=five_previous, params=params)
    assert stalled.flags == ("stuck_sensor",)
    assert stalled.quality == 0.5
    assert not stalled.usable  # stuck readings carry no new signal


def test_neighbour_spike_is_downweighted_but_kept():
    result = check_reading(400.0, neighbours=[120.0, 130.0, 125.0])
    assert result.flags == ("neighbour_spike",)
    assert result.quality == 0.5
    assert result.usable
    normal = check_reading(180.0, neighbours=[120.0, 130.0, 125.0])
    assert normal.passed


def test_spike_check_needs_two_neighbours():
    assert check_reading(400.0, neighbours=[120.0]).passed


def test_annotate_readings_flags_injected_faults(full_dataset, city):
    annotated = annotate_readings(full_dataset.readings)
    assert {"qc_flags", "quality", "usable"} <= set(annotated.columns)
    assert str(annotated["ts"].dt.tz) == "UTC"

    t0 = pd.Timestamp("2026-10-01", tz="UTC")

    def row(station_id: str, hours: int) -> pd.Series:
        subset = annotated[
            (annotated["station_id"] == station_id)
            & (annotated["ts"] == t0 + pd.Timedelta(hours=hours))
        ]
        assert len(subset) == 1
        return subset.iloc[0]

    stalled = row("DL-ROHINI", 320)
    assert "stuck_sensor" in stalled["qc_flags"]
    assert not stalled["usable"]

    spike = row("DL-ITO", 500)
    assert "neighbour_spike" in spike["qc_flags"]
    assert spike["usable"]
    assert spike["quality"] == 0.5

    high = row("DL-ANAND-VIHAR", 700)
    assert "out_of_range" in high["qc_flags"]
    assert not high["usable"]

    low = row("DL-SIRIFORT", 701)
    assert "out_of_range" in low["qc_flags"]
    assert not low["usable"]

    clean_fraction = annotated["qc_flags"].map(len).eq(0).mean()
    assert clean_fraction > 0.97
    assert annotated["usable"].mean() > 0.99


def test_annotate_readings_rejects_missing_columns():
    frame = pd.DataFrame({"station_id": ["a"], "ts": [pd.Timestamp("2026-10-01", tz="UTC")]})
    try:
        annotate_readings(frame)
    except ValueError as exc:
        assert "pm25" in str(exc)
    else:
        raise AssertionError("expected ValueError")
