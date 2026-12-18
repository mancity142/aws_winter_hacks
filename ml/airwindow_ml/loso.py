"""Leave-one-station-out calibration, trust bands and time-alignment ablation (B3).

Procedure:
    1. For every target hour, hold out one station and estimate PM2.5 at its
       coordinates from the other stations (time-aligned IDW). Compare with the
       held-out station's actual reading at that hour.
    2. Calibrate the raw interval multiplier ``q80`` so the 80% interval covers
       about 80% of held-out errors. Fit on the first 70% of days, check coverage
       on the held-out last 30% of days.
    3. Set trust-band width thresholds from the calibrated interval-width terciles
       on the calibration window, then verify that Low-trust errors exceed
       High-trust errors on the holdout window.
    4. Repeat with alignment off to measure the ablation of time alignment.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from .config import ESTIMATE_MODEL_VERSION, CityConfig
from .spatial import (
    Calibration,
    SpatialParams,
    build_station_series,
    estimate_ground,
    trust_band,
)
from .timeutil import iso_z

_DEFAULT_PARAMS = SpatialParams()
_DEFAULT_CALIBRATION = Calibration()

SAMPLE_COLUMNS = [
    "ts",
    "station_id",
    "observed",
    "estimate_mean",
    "raw_half_width",
    "age_min",
    "age_eff_min",
    "dist_eff_km",
    "n_contributors",
    "alignment_applied",
    "nearest_station_id",
    "nearest_value",
    "nearest_age_min",
    "nearest_dist_km",
]


def loso_samples(
    city: CityConfig,
    annotated_readings: pd.DataFrame,
    params: SpatialParams = _DEFAULT_PARAMS,
    calibration: Calibration = _DEFAULT_CALIBRATION,
    alignment: bool = True,
    step_hours: int = 1,
) -> pd.DataFrame:
    """Generate leave-one-station-out samples for every usable held-out reading."""
    series_map = build_station_series(annotated_readings, city)
    if not series_map:
        return pd.DataFrame(columns=SAMPLE_COLUMNS)
    stamps = sorted({stamp for series in series_map.values() for stamp in series.ts})
    grid = pd.date_range(stamps[0].floor("h"), stamps[-1].floor("h"),
                         freq=f"{step_hours}h", tz="UTC")
    rows: list[dict[str, Any]] = []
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
            estimate = estimate_ground(
                held_out.station_id,
                held_out.lat,
                held_out.lon,
                target,
                contributors,
                params=params,
                calibration=calibration,
                align=alignment,
            )
            if estimate is None:
                continue
            nearest = min(estimate.contributors, key=lambda c: c.distance_km)
            nearest_latest = contributors[nearest.station_id].latest_at(target, params.max_age_min)
            if nearest_latest is None:
                continue
            age_eff = sum(c.age_min * c.weight for c in estimate.contributors)
            dist_eff = sum(c.distance_km * c.weight for c in estimate.contributors)
            rows.append(
                {
                    "ts": target,
                    "station_id": held_out.station_id,
                    "observed": float(truth[0]),
                    "estimate_mean": estimate.pm25_mean,
                    "raw_half_width": estimate.raw_half_width,
                    "age_min": estimate.data_age_min,
                    "age_eff_min": age_eff,
                    "dist_eff_km": dist_eff,
                    "n_contributors": len(estimate.contributors),
                    "alignment_applied": estimate.alignment_applied,
                    "nearest_station_id": nearest.station_id,
                    "nearest_value": float(nearest_latest[1]),
                    "nearest_age_min": nearest_latest[3],
                    "nearest_dist_km": nearest.distance_km,
                }
            )
    if not rows:
        return pd.DataFrame(columns=SAMPLE_COLUMNS)
    return pd.DataFrame(rows, columns=SAMPLE_COLUMNS)


def add_calibrated_columns(samples: pd.DataFrame, calibration: Calibration) -> pd.DataFrame:
    """Apply a calibration to raw LOSO samples and add error/coverage columns."""
    out = samples.copy()
    out["half_width"] = calibration.q80 * out["raw_half_width"]
    out["p10_cal"] = (out["estimate_mean"] - out["half_width"]).clip(lower=0.0)
    out["p90_cal"] = out["estimate_mean"] + out["half_width"]
    out["interval_width"] = out["p90_cal"] - out["p10_cal"]
    out["abs_err"] = (out["estimate_mean"] - out["observed"]).abs()
    out["error"] = out["estimate_mean"] - out["observed"]
    out["covered"] = (out["observed"] >= out["p10_cal"]) & (out["observed"] <= out["p90_cal"])
    out["nearest_abs_err"] = (out["nearest_value"] - out["observed"]).abs()
    out["trust"] = [trust_band(2.0 * half, calibration) for half in out["half_width"]]
    return out


def _metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"n": 0}
    mae = float(frame["abs_err"].mean())
    nearest_mae = float(frame["nearest_abs_err"].mean())
    return {
        "n": int(len(frame)),
        "mae": round(mae, 2),
        "rmse": round(float(np.sqrt(np.mean(frame["error"] ** 2))), 2),
        "bias": round(float(frame["error"].mean()), 2),
        "coverage80": round(float(frame["covered"].mean()), 4),
        "mean_interval_width": round(float(frame["interval_width"].mean()), 2),
        "mae_nearest_baseline": round(nearest_mae, 2),
        "skill_vs_nearest_pct": round(100.0 * (1.0 - mae / nearest_mae), 2) if nearest_mae > 0
        else None,
    }


def trust_band_metrics(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for band in ("high", "medium", "low"):
        subset = frame[frame["trust"] == band]
        if subset.empty:
            result[band] = {"n": 0}
            continue
        result[band] = {
            "n": int(len(subset)),
            "mae": round(float(subset["abs_err"].mean()), 2),
            "coverage80": round(float(subset["covered"].mean()), 4),
            "mean_interval_width": round(float(subset["interval_width"].mean()), 2),
            "mean_age_min": round(float(subset["age_min"].mean()), 1),
            "mean_effective_age_min": round(float(subset["age_eff_min"].mean()), 1),
            "mean_dist_km": round(float(subset["dist_eff_km"].mean()), 2),
        }
    return result


def fit_error_growth(frame: pd.DataFrame) -> dict[str, Any]:
    """Least-squares fit of |error| on distance and effective age."""
    if len(frame) < 3:
        return {}
    x = np.column_stack(
        [
            np.ones(len(frame)),
            frame["dist_eff_km"].to_numpy(dtype=float),
            frame["age_eff_min"].to_numpy(dtype=float) / 60.0,
        ]
    )
    y = frame["abs_err"].to_numpy(dtype=float)
    coefs, *_ = np.linalg.lstsq(x, y, rcond=None)
    return {
        "intercept_ug_m3": round(float(coefs[0]), 2),
        "ug_m3_per_km": round(float(coefs[1]), 3),
        "ug_m3_per_age_hour": round(float(coefs[2]), 3),
    }


def _bucket_metrics(frame: pd.DataFrame, column: str, bins: list[float]) -> list[dict[str, Any]]:
    labels = [f"{bins[i]:g}-{bins[i + 1]:g}" for i in range(len(bins) - 1)]
    buckets = pd.cut(frame[column], bins=bins, right=False, labels=labels)
    output: list[dict[str, Any]] = []
    for label in labels:
        subset = frame[buckets == label]
        output.append(
            {
                "bucket": str(label),
                "n": int(len(subset)),
                "mae": round(float(subset["abs_err"].mean()), 2) if len(subset) else None,
                "coverage80": round(float(subset["covered"].mean()), 4) if len(subset) else None,
            }
        )
    return output


def run_loso_calibration(
    city: CityConfig,
    annotated_readings: pd.DataFrame,
    params: SpatialParams = _DEFAULT_PARAMS,
    dataset_version: str | None = None,
    step_hours: int = 1,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run the full B3 calibration and ablation. Returns (payload, aligned, unaligned)."""
    raw_calibration = Calibration(q80=1.0, source="uncalibrated")
    aligned_raw = loso_samples(
        city, annotated_readings, params=params, calibration=raw_calibration,
        alignment=True, step_hours=step_hours,
    )
    unaligned_raw = loso_samples(
        city, annotated_readings, params=params, calibration=raw_calibration,
        alignment=False, step_hours=step_hours,
    )
    if aligned_raw.empty:
        raise ValueError("LOSO produced no samples; check the input readings")

    unique_ts = np.sort(aligned_raw["ts"].unique())
    split_ts = unique_ts[min(len(unique_ts) - 1, int(len(unique_ts) * 0.7))]
    fit_frame = aligned_raw[aligned_raw["ts"] < split_ts]
    if fit_frame.empty:
        fit_frame = aligned_raw

    ratios = (fit_frame["abs_err"] if "abs_err" in fit_frame else
              (fit_frame["estimate_mean"] - fit_frame["observed"]).abs()) / fit_frame[
        "raw_half_width"
    ]
    q80 = max(float(np.quantile(ratios.to_numpy(dtype=float), 0.80)), 0.25)
    fit_widths = 2.0 * q80 * fit_frame["raw_half_width"].to_numpy(dtype=float)
    high_width = float(np.quantile(fit_widths, 1.0 / 3.0))
    medium_width = float(np.quantile(fit_widths, 2.0 / 3.0))
    if medium_width <= high_width:
        medium_width = high_width + 1.0
    calibration = Calibration(
        q80=round(q80, 4),
        trust_high_width=round(high_width, 2),
        trust_medium_width=round(medium_width, 2),
        model_version=ESTIMATE_MODEL_VERSION,
        dataset_version=dataset_version,
        source="loso",
    )

    aligned = add_calibrated_columns(aligned_raw, calibration)
    unaligned = add_calibrated_columns(unaligned_raw, calibration)
    holdout_mask = aligned["ts"] >= split_ts
    unaligned_holdout = unaligned["ts"] >= split_ts

    aligned_holdout = aligned[holdout_mask]
    aligned_fit = aligned[~holdout_mask]
    unaligned_eval = unaligned[unaligned_holdout]
    aligned_eval = aligned_holdout

    aligned_metrics = _metrics(aligned_eval)
    unaligned_metrics = _metrics(unaligned_eval)
    delta = (
        round(
            100.0
            * (unaligned_metrics["mae"] - aligned_metrics["mae"])
            / unaligned_metrics["mae"],
            2,
        )
        if unaligned_metrics.get("mae")
        else None
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_version": dataset_version,
        "model_version": calibration.model_version,
        "calibration": calibration.to_dict(),
        "split": {
            "calibration_until": iso_z(split_ts),
            "calibration_fraction": 0.7,
            "fit_samples": int(len(aligned_fit)),
            "holdout_samples": int(len(aligned_holdout)),
        },
        "sample_counts": {
            "aligned_total": int(len(aligned)),
            "unaligned_total": int(len(unaligned)),
            "stations": int(aligned["station_id"].nunique()),
        },
        "metrics": {
            "in_sample": _metrics(aligned_fit),
            "holdout": aligned_metrics,
            "holdout_trust_bands": trust_band_metrics(aligned_holdout),
            "all_samples": _metrics(aligned),
            "error_growth": fit_error_growth(aligned),
            "by_age_bucket": _bucket_metrics(
                aligned, "age_eff_min", [0.0, 30.0, 60.0, 120.0, 240.0, 100000.0]
            ),
            "by_distance_bucket": _bucket_metrics(
                aligned, "dist_eff_km", [0.0, 2.0, 5.0, 10.0, 20.0, 1000.0]
            ),
        },
        "ablation": {
            "description": "Time alignment on versus off, same calibration and holdout window",
            "aligned": {"holdout": aligned_metrics, "all_samples": _metrics(aligned)},
            "unaligned": {
                "holdout": unaligned_metrics,
                "all_samples": _metrics(unaligned),
            },
            "delta_mae_holdout_pct": delta,
            "aligned_helps": bool(
                aligned_metrics.get("mae") is not None
                and unaligned_metrics.get("mae") is not None
                and aligned_metrics["mae"] < unaligned_metrics["mae"]
            ),
        },
    }
    return payload, aligned, unaligned


def load_calibration_file(path: str) -> Calibration:
    """Load calibration parameters from a loso_calibration.json payload."""
    import json
    from pathlib import Path

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "calibration" in raw:
        return Calibration.from_dict(raw["calibration"])
    return Calibration.from_dict(raw)


def with_alignment(params: SpatialParams, alignment: bool) -> SpatialParams:
    return replace(params, align=alignment)
