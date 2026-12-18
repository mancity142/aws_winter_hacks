"""Tests for B2: time alignment, IDW estimator and Estimate contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airwindow_ml.config import CityConfig
from airwindow_ml.contracts import validate_estimate
from airwindow_ml.qc import annotate_readings
from airwindow_ml.spatial import (
    Calibration,
    SpatialParams,
    StationSeries,
    align_reading,
    build_station_series,
    city_index_at,
    estimate_ground,
    haversine_km,
    trust_band,
)
from airwindow_ml.timeutil import to_utc

T0 = pd.Timestamp("2026-11-20T00:00:00Z")
GROUND = (28.61, 77.21)


def series(station_id: str, lat: float, lon: float, pairs: list[tuple]) -> StationSeries:
    return StationSeries(
        station_id=station_id,
        lat=lat,
        lon=lon,
        ts=[to_utc(ts) for ts, _ in pairs],
        pm25=[float(value) for _, value in pairs],
        quality=[1.0] * len(pairs),
    )


def test_haversine_known_distance():
    distance = haversine_km(28.61, 77.21, 28.4595, 77.0266)
    assert 15.0 < distance < 25.0
    assert haversine_km(28.61, 77.21, 28.61, 77.21) == pytest.approx(0.0, abs=1e-9)


def test_uniform_field_returns_exact_value():
    series_map = {
        "near": series("near", 28.62, 77.22, [(T0, 100.0)]),
        "far": series("far", 28.70, 77.30, [(T0, 100.0)]),
        "far2": series("far2", 28.50, 77.10, [(T0, 100.0)]),
    }
    estimate = estimate_ground("g1", *GROUND, T0, series_map, params=SpatialParams(align=False))
    assert estimate is not None
    assert estimate.pm25_mean == pytest.approx(100.0, abs=1e-9)
    assert estimate.p10 == pytest.approx(100.0 - estimate.half_width)
    assert estimate.p90 == pytest.approx(100.0 + estimate.half_width)

    weights = {c.station_id: c.weight for c in estimate.contributors}
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["near"] > weights["far"]
    assert weights["near"] > 0.9
    assert estimate.data_age_min == 0
    assert estimate.raw_half_width == pytest.approx(estimate.half_width)


def test_older_data_widens_interval():
    params = SpatialParams(align=False)
    fresh = {
        "a": series("a", 28.62, 77.22, [(T0, 120.0)]),
        "b": series("b", 28.65, 77.25, [(T0, 130.0)]),
    }
    stale = {
        "a": series("a", 28.62, 77.22, [(T0 - pd.Timedelta(hours=2), 120.0)]),
        "b": series("b", 28.65, 77.25, [(T0 - pd.Timedelta(hours=2), 130.0)]),
    }
    fresh_est = estimate_ground("g1", *GROUND, T0, fresh, params=params)
    stale_est = estimate_ground("g1", *GROUND, T0, stale, params=params)
    assert fresh_est is not None and stale_est is not None
    assert stale_est.width > fresh_est.width
    assert stale_est.data_age_min == 120


def test_time_alignment_follows_city_trend():
    t_later = T0 + pd.Timedelta(hours=3)
    series_map = {
        "stale": series("stale", 28.62, 77.22, [(T0, 100.0)]),
        "fresh1": series("fresh1", 28.70, 77.30, [(T0, 100.0), (t_later, 200.0)]),
        "fresh2": series("fresh2", 28.50, 77.10, [(T0, 104.0), (t_later, 205.0)]),
    }
    params = SpatialParams(align=True)
    aligned, factor = align_reading(100.0, T0, t_later, series_map, "stale", params)
    expected_factor = ((200.0 + 205.0) / 2.0) / ((100.0 + 104.0) / 2.0)
    assert factor == pytest.approx(expected_factor)
    assert aligned == pytest.approx(100.0 * expected_factor)
    unaligned, factor_off = align_reading(100.0, T0, t_later, series_map, "stale",
                                          SpatialParams(align=False))
    assert unaligned == pytest.approx(100.0)
    assert factor_off == pytest.approx(1.0)


def test_fresh_reading_is_not_aligned():
    series_map = {
        "a": series("a", 28.62, 77.22, [(T0, 100.0)]),
        "b": series("b", 28.70, 77.30, [(T0, 100.0)]),
    }
    aligned, factor = align_reading(100.0, T0, T0 + pd.Timedelta(minutes=20),
                                    series_map, "a", SpatialParams())
    assert aligned == pytest.approx(100.0)
    assert factor == pytest.approx(1.0)


def test_city_index_excludes_requested_station():
    series_map = {
        "a": series("a", 28.62, 77.22, [(T0, 100.0)]),
        "b": series("b", 28.70, 77.30, [(T0, 320.0)]),
        "c": series("c", 28.50, 77.10, [(T0, 330.0)]),
    }
    assert city_index_at(series_map, T0, exclude="a") == pytest.approx(325.0)
    assert city_index_at(series_map, T0) == pytest.approx(320.0)
    assert city_index_at(series_map, T0, exclude=["a", "b", "c"]) is None


def test_alignment_improves_stale_estimate():
    t_later = T0 + pd.Timedelta(hours=3)
    series_map = {
        "near_stale": series("near_stale", 28.61, 77.21, [(T0, 100.0)]),
        "b": series("b", 28.70, 77.30, [(T0, 102.0), (t_later, 200.0)]),
        "c": series("c", 28.50, 77.10, [(T0, 104.0), (t_later, 205.0)]),
    }
    aligned = estimate_ground("g1", *GROUND, t_later, series_map, align=True)
    raw = estimate_ground("g1", *GROUND, t_later, series_map, align=False)
    assert aligned is not None and raw is not None
    assert aligned.alignment_applied
    assert not raw.alignment_applied
    assert aligned.pm25_mean > raw.pm25_mean + 50.0


def test_no_recent_data_returns_none():
    old = T0 - pd.Timedelta(hours=6)
    series_map = {"a": series("a", 28.62, 77.22, [(old, 120.0)])}
    assert estimate_ground("g1", *GROUND, T0, series_map) is None
    assert estimate_ground("g1", *GROUND, T0, {}) is None


def test_min_contributors_is_enforced():
    series_map = {"a": series("a", 28.62, 77.22, [(T0, 120.0)])}
    params = SpatialParams(min_contributors=2)
    assert estimate_ground("g1", *GROUND, T0, series_map, params=params) is None


def test_trust_bands_follow_calibration_thresholds():
    calibration = Calibration(trust_high_width=40.0, trust_medium_width=100.0)
    assert trust_band(10.0, calibration) == "high"
    assert trust_band(40.0, calibration) == "high"
    assert trust_band(40.1, calibration) == "medium"
    assert trust_band(100.1, calibration) == "low"


def test_calibration_multiplies_interval():
    series_map = {
        "a": series("a", 28.62, 77.22, [(T0, 120.0)]),
        "b": series("b", 28.65, 77.25, [(T0, 130.0)]),
    }
    plain = estimate_ground("g1", *GROUND, T0, series_map)
    wide = estimate_ground("g1", *GROUND, T0, series_map, calibration=Calibration(q80=2.0))
    assert plain is not None and wide is not None
    assert wide.half_width == pytest.approx(2.0 * plain.half_width)
    assert wide.p10 == pytest.approx(wide.pm25_mean - wide.half_width)


def test_estimate_contract_is_valid(city: CityConfig, small_dataset):
    annotated = annotate_readings(small_dataset.readings)
    series_map = build_station_series(annotated, city)
    as_of = pd.Timestamp("2026-11-22T10:00:00Z")
    estimate = estimate_ground("g1", city.ground("g1").lat, city.ground("g1").lon,
                               as_of, series_map, calibration=Calibration(q80=1.1))
    assert estimate is not None
    payload = estimate.to_contract("run-test-1")
    validate_estimate(payload)
    assert payload["schema_version"] == "1.0"
    assert payload["ground_id"] == "g1"
    assert payload["correlation_id"] == "run-test-1"
    assert payload["as_of"] == "2026-11-22T10:00:00Z"
    assert payload["p10"] <= payload["pm25_mean"] <= payload["p90"]
    assert payload["trust"] in ("high", "medium", "low")
    assert payload["data_age_min"] >= 0
    assert payload["contributors"]
    assert sum(c["weight"] for c in payload["contributors"]) == pytest.approx(1.0, abs=1e-3)
    assert payload["model_version"].startswith("est-")


def test_latest_at_lookup_and_exact_lookup():
    station = series("a", 28.6, 77.2, [(T0, 100.0), (T0 + pd.Timedelta(hours=1), 110.0)])
    assert station.latest_at(T0 + pd.Timedelta(minutes=30), 120)[3] == 30
    assert station.latest_at(T0 - pd.Timedelta(minutes=1), 120) is None
    assert station.latest_at(T0 + pd.Timedelta(hours=5), 120) is None
    assert station.at_exact(T0 + pd.Timedelta(hours=1)) == (110.0, 1.0)
    assert station.at_exact(T0 + pd.Timedelta(minutes=30)) is None
    assert np.allclose(station.pm25, [100.0, 110.0])
