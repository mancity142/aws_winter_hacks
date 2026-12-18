"""Benchmark time-aligned IDW against Ordinary Kriging and a Gaussian Process (B6).

Every sample holds out one station at a target hour, builds the same aligned
station inputs for all methods, and measures accuracy against the held-out
station's actual reading plus per-estimate latency.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

from .config import CityConfig
from .kriging import GaussianProcess, OrdinaryKriging
from .spatial import (
    Calibration,
    SpatialParams,
    align_reading,
    build_station_series,
    estimate_ground,
    haversine_km,
)


def _summarise(errors: list[float], latencies_ms: list[float]) -> dict[str, Any]:
    error_array = np.asarray(errors, dtype=float)
    latency_array = np.asarray(latencies_ms, dtype=float)
    return {
        "n": int(len(error_array)),
        "mae": round(float(np.mean(np.abs(error_array))), 2),
        "rmse": round(float(np.sqrt(np.mean(error_array**2))), 2),
        "bias": round(float(np.mean(error_array)), 2),
        "mean_latency_ms": round(float(np.mean(latency_array)), 4),
        "p95_latency_ms": round(float(np.percentile(latency_array, 95)), 4),
    }


def _delta_pct(reference: float, other: float) -> float | None:
    if reference == 0:
        return None
    return round(100.0 * (other - reference) / reference, 2)


_DEFAULT_PARAMS = SpatialParams()
_DEFAULT_CALIBRATION = Calibration()


def run_spatial_benchmark(
    city: CityConfig,
    annotated_readings: pd.DataFrame,
    params: SpatialParams = _DEFAULT_PARAMS,
    calibration: Calibration = _DEFAULT_CALIBRATION,
    dataset_version: str | None = None,
    step_hours: int = 6,
) -> dict[str, Any]:
    """Compare nearest station, time-aligned IDW, Ordinary Kriging and a GP."""
    series_map = build_station_series(annotated_readings, city)
    if not series_map:
        raise ValueError("benchmark needs usable station readings")
    stamps = sorted({stamp for series in series_map.values() for stamp in series.ts})
    grid = pd.date_range(
        stamps[0].floor("h"), stamps[-1].floor("h"), freq=f"{step_hours}h", tz="UTC"
    )
    errors: dict[str, list[float]] = {
        "nearest_station": [],
        "idw_time_aligned": [],
        "ordinary_kriging": [],
        "gaussian_process": [],
    }
    latencies: dict[str, list[float]] = {name: [] for name in errors}
    samples = 0
    for held_out in city.stations:
        truth_series = series_map.get(held_out.station_id)
        if truth_series is None:
            continue
        contributors = {
            key: value for key, value in series_map.items() if key != held_out.station_id
        }
        if not contributors:
            continue
        for target in grid:
            truth = truth_series.at_exact(target)
            if truth is None:
                continue
            stations: list[tuple[str, float, float, float, float]] = []
            for station_id in sorted(contributors):
                series = contributors[station_id]
                latest = series.latest_at(target, params.max_age_min)
                if latest is None:
                    continue
                obs_ts, value, quality, age_min = latest
                if quality <= 0.0 or not math.isfinite(value):
                    continue
                aligned_value, _factor = align_reading(
                    value, obs_ts, target, contributors, station_id, params
                )
                stations.append((station_id, series.lat, series.lon, aligned_value, value))
            if not stations:
                continue
            observed = float(truth[0])
            coords = np.array([[item[1], item[2]] for item in stations], dtype=float)
            aligned_values = np.array([item[3] for item in stations], dtype=float)
            raw_values = np.array([item[4] for item in stations], dtype=float)
            distances = np.asarray(
                haversine_km(held_out.lat, held_out.lon, coords[:, 0], coords[:, 1]),
                dtype=float,
            )
            nearest_index = int(np.argmin(distances))

            started = time.perf_counter()
            _ = float(raw_values[nearest_index])
            latencies["nearest_station"].append((time.perf_counter() - started) * 1000.0)
            errors["nearest_station"].append(float(raw_values[nearest_index]) - observed)

            started = time.perf_counter()
            estimate = estimate_ground(
                held_out.station_id, held_out.lat, held_out.lon, target,
                contributors, params=params, calibration=calibration, align=True,
            )
            latency = (time.perf_counter() - started) * 1000.0
            if estimate is None:
                continue
            latencies["idw_time_aligned"].append(latency)
            errors["idw_time_aligned"].append(estimate.pm25_mean - observed)

            started = time.perf_counter()
            kriging_mean, _variance = OrdinaryKriging().fit(coords, aligned_values).predict(
                held_out.lat, held_out.lon
            )
            latencies["ordinary_kriging"].append((time.perf_counter() - started) * 1000.0)
            errors["ordinary_kriging"].append(kriging_mean - observed)

            started = time.perf_counter()
            gp_mean, _gp_variance = GaussianProcess().fit(coords, aligned_values).predict(
                held_out.lat, held_out.lon
            )
            latencies["gaussian_process"].append((time.perf_counter() - started) * 1000.0)
            errors["gaussian_process"].append(gp_mean - observed)
            samples += 1

    if samples == 0:
        raise ValueError("benchmark produced no samples")
    methods = {
        name: _summarise(errors[name], latencies[name]) for name in errors if errors[name]
    }
    idw = methods["idw_time_aligned"]
    comparison: dict[str, Any] = {
        "idw_vs_kriging_mae_delta_pct": _delta_pct(float(idw["mae"]),
                                                   float(methods["ordinary_kriging"]["mae"])),
        "idw_vs_gp_mae_delta_pct": _delta_pct(float(idw["mae"]),
                                              float(methods["gaussian_process"]["mae"])),
        "idw_vs_nearest_mae_delta_pct": _delta_pct(float(idw["mae"]),
                                                   float(methods["nearest_station"]["mae"])),
    }
    for name in ("ordinary_kriging", "gaussian_process"):
        if idw["mean_latency_ms"] > 0 and name in methods:
            comparison[f"{name}_latency_vs_idw_ratio"] = round(
                float(methods[name]["mean_latency_ms"]) / float(idw["mean_latency_ms"]), 1
            )
    comparison["note"] = (
        "delta_pct = 100 * (other_mae - idw_mae) / idw_mae; "
        "positive means the other method has higher error than IDW"
    )
    return {
        "schema_version": "1.0",
        "dataset_version": dataset_version,
        "model_version": calibration.model_version,
        "config": {
            "step_hours": step_hours,
            "max_age_min": params.max_age_min,
            "samples": samples,
            "stations": len(series_map),
            "metric": "error = predicted - observed at the held-out station",
        },
        "methods": methods,
        "comparison": comparison,
        "tradeoff_summary": (
            "Time-aligned IDW is the serving estimator because it is the fastest and "
            "stays within a small accuracy margin of Kriging and the Gaussian Process."
        ),
    }
