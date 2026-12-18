"""Tests for B6: Ordinary Kriging, Gaussian Process and the spatial benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airwindow_ml.benchmark import run_spatial_benchmark
from airwindow_ml.kriging import GaussianProcess, OrdinaryKriging, VariogramParams
from airwindow_ml.qc import annotate_readings
from airwindow_ml.synthetic import generate_synthetic_dataset


def test_variogram_semivariance_starts_at_zero():
    variogram = VariogramParams(nugget=5.0, sill=100.0, range_km=10.0)
    assert variogram.semivariance(0.0) == 0.0
    value = variogram.semivariance(10.0)
    expected = 5.0 + 100.0 * (1.0 - np.exp(-1.0))
    assert value == pytest.approx(expected)
    assert variogram.semivariance(np.array([0.0, 10.0]))[0] == 0.0


def test_ordinary_kriging_recovers_smooth_field():
    lats = np.array([28.55, 28.55, 28.65, 28.65, 28.60])
    lons = np.array([77.15, 77.25, 77.15, 77.25, 77.20])
    coords = np.column_stack([lats, lons])
    values = 100.0 + 200.0 * (lats - 28.6) + 150.0 * (lons - 77.2)
    model = OrdinaryKriging().fit(coords, values)
    mean, variance = model.predict(28.60, 77.20)
    expected = 100.0 + 200.0 * 0.0 + 150.0 * 0.0
    assert abs(mean - expected) < 8.0
    assert variance >= 0.0
    assert model.variogram.range_km > 0.0
    assert model.variogram.sill > 0.0


def test_ordinary_kriging_single_station_and_validation():
    model = OrdinaryKriging().fit(np.array([[28.6, 77.2]]), np.array([140.0]))
    mean, variance = model.predict(28.7, 77.3)
    assert mean == pytest.approx(140.0)
    assert variance >= 0.0
    with pytest.raises(ValueError):
        OrdinaryKriging().fit(np.zeros((2, 2)), np.array([1.0]))
    with pytest.raises(ValueError):
        OrdinaryKriging().fit(np.zeros((0, 2)), np.zeros(0))


def test_gaussian_process_near_data_and_uncertainty_growth():
    coords = np.array([[28.60, 77.20], [28.61, 77.21], [28.62, 77.22], [28.59, 77.19]])
    values = np.array([150.0, 152.0, 148.0, 151.0])
    model = GaussianProcess().fit(coords, values)
    near_mean, near_var = model.predict(28.605, 77.205)
    far_mean, far_var = model.predict(28.80, 77.40)
    assert abs(near_mean - 151.0) < 6.0
    assert near_var < far_var
    assert far_var > 0.0
    assert far_mean >= 0.0
    assert model.length_scale_km in (3.0, 6.0, 12.0, 25.0, 50.0)
    assert model.noise_var > 0.0


def test_gaussian_process_single_station_and_validation():
    model = GaussianProcess().fit(np.array([[28.6, 77.2]]), np.array([140.0]))
    mean, variance = model.predict(28.7, 77.3)
    assert mean == pytest.approx(140.0)
    assert variance > 0.0
    with pytest.raises(ValueError):
        GaussianProcess().fit(np.zeros((0, 2)), np.zeros(0))


def test_spatial_benchmark_on_small_window(city):
    dataset = generate_synthetic_dataset(city, "2026-11-16", "2026-11-24", seed=17)
    annotated = annotate_readings(dataset.readings)
    payload = run_spatial_benchmark(
        city, annotated, dataset_version="v-test", step_hours=12
    )
    assert payload["dataset_version"] == "v-test"
    assert payload["config"]["samples"] > 100
    methods = payload["methods"]
    assert set(methods) == {
        "nearest_station",
        "idw_time_aligned",
        "ordinary_kriging",
        "gaussian_process",
    }
    counts = {block["n"] for block in methods.values()}
    assert len(counts) == 1
    for block in methods.values():
        assert block["mae"] >= 0.0
        assert block["mean_latency_ms"] > 0.0
        assert block["p95_latency_ms"] >= block["mean_latency_ms"] * 0.5
    # time-aligned IDW beats the nearest-station baseline
    assert methods["idw_time_aligned"]["mae"] < methods["nearest_station"]["mae"]
    assert payload["comparison"]["idw_vs_nearest_mae_delta_pct"] > 0
    assert payload["comparison"]["ordinary_kriging_latency_vs_idw_ratio"] > 1.0


def test_spatial_benchmark_rejects_empty_input(city):
    empty = pd.DataFrame(columns=["station_id", "ts", "pm25", "source", "quality"])
    with pytest.raises(ValueError):
        run_spatial_benchmark(city, empty)
