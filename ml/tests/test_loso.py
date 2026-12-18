"""Tests for B3: LOSO calibration, trust bands and time-alignment ablation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from airwindow_ml.loso import (
    SAMPLE_COLUMNS,
    add_calibrated_columns,
    load_calibration_file,
    loso_samples,
    run_loso_calibration,
)
from airwindow_ml.qc import annotate_readings
from airwindow_ml.spatial import Calibration
from airwindow_ml.synthetic import generate_synthetic_dataset


@pytest.fixture(scope="module")
def annotated(city):
    dataset = generate_synthetic_dataset(city, "2026-10-20", "2026-11-10", seed=5)
    return annotate_readings(dataset.readings)


def test_loso_samples_have_expected_fields(city, annotated):
    samples = loso_samples(city, annotated)
    assert list(samples.columns) == SAMPLE_COLUMNS
    assert len(samples) > 1000
    assert samples["station_id"].nunique() == len(city.stations)
    assert (samples["observed"] > 0).all()
    assert (samples["raw_half_width"] > 0).all()
    assert (samples["n_contributors"] >= 1).all()
    assert samples["alignment_applied"].dtype == bool
    assert set(samples["ts"].dt.tz.__str__().split("/"))  # tz-aware timestamps
    assert str(samples["ts"].dt.tz) == "UTC"


def test_loso_samples_handle_short_windows(city):
    dataset = generate_synthetic_dataset(city, "2026-11-20", "2026-11-20", seed=2)
    rows = loso_samples(city, annotate_readings(dataset.readings))
    assert len(rows) > 0
    assert rows["ts"].nunique() <= 25


def test_loso_samples_on_empty_frame(city):
    empty = pd.DataFrame(columns=["station_id", "ts", "pm25", "source", "quality"])
    rows = loso_samples(city, empty)
    assert rows.empty
    assert list(rows.columns) == SAMPLE_COLUMNS


def test_add_calibrated_columns_math():
    frame = pd.DataFrame(
        {
            "observed": [100.0, 140.0, 90.0],
            "estimate_mean": [110.0, 130.0, 100.0],
            "raw_half_width": [10.0, 10.0, 20.0],
            "nearest_value": [105.0, 150.0, 80.0],
        }
    )
    calibration = Calibration(q80=2.0, trust_high_width=30.0, trust_medium_width=60.0)
    out = add_calibrated_columns(frame, calibration)
    assert list(out["half_width"]) == [20.0, 20.0, 40.0]
    assert list(out["p10_cal"]) == [90.0, 110.0, 60.0]
    assert list(out["p90_cal"]) == [130.0, 150.0, 140.0]
    assert list(out["abs_err"]) == [10.0, 10.0, 10.0]
    assert list(out["covered"]) == [True, True, True]
    assert list(out["nearest_abs_err"]) == [5.0, 10.0, 10.0]
    assert list(out["trust"]) == ["medium", "medium", "low"]


def test_calibration_ablation_and_trust_bands(city, annotated):
    payload, aligned, unaligned = run_loso_calibration(
        city, annotated, dataset_version="v-test"
    )
    calibration = Calibration.from_dict(payload["calibration"])
    assert 0.2 < calibration.q80 < 3.0
    assert calibration.trust_high_width < calibration.trust_medium_width
    assert payload["dataset_version"] == "v-test"
    assert payload["model_version"] == calibration.model_version
    assert payload["sample_counts"]["aligned_total"] == len(aligned)
    assert payload["sample_counts"]["unaligned_total"] == len(unaligned)

    metrics = payload["metrics"]
    # calibration lands close to 80% coverage on the calibration window
    assert 0.74 <= metrics["in_sample"]["coverage80"] <= 0.86
    assert 0.65 <= metrics["holdout"]["coverage80"] <= 0.92
    # estimates beat the nearest-station baseline
    assert metrics["holdout"]["mae"] < metrics["holdout"]["mae_nearest_baseline"]
    assert metrics["holdout"]["skill_vs_nearest_pct"] > 0

    bands = metrics["holdout_trust_bands"]
    assert bands["high"]["n"] > 0 and bands["low"]["n"] > 0
    assert bands["low"]["mae"] > bands["high"]["mae"]
    assert bands["low"]["mean_interval_width"] > bands["high"]["mean_interval_width"]

    ablation = payload["ablation"]
    assert ablation["aligned_helps"] is True
    assert ablation["delta_mae_holdout_pct"] > 0.0
    assert ablation["aligned"]["holdout"]["mae"] < ablation["unaligned"]["holdout"]["mae"]


def test_calibration_file_roundtrip(tmp_path, city, annotated):
    payload, _, _ = run_loso_calibration(city, annotated, dataset_version="v-test")
    path = tmp_path / "loso_calibration.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_calibration_file(str(path))
    expected = Calibration.from_dict(payload["calibration"])
    assert loaded.q80 == pytest.approx(expected.q80)
    assert loaded.trust_high_width == pytest.approx(expected.trust_high_width)
    assert loaded.trust_medium_width == pytest.approx(expected.trust_medium_width)


def test_error_growth_fit_is_reported(city, annotated):
    payload, _, _ = run_loso_calibration(city, annotated, dataset_version="v-test")
    growth = payload["metrics"]["error_growth"]
    assert set(growth) == {"intercept_ug_m3", "ug_m3_per_km", "ug_m3_per_age_hour"}
    assert np.isfinite(growth["ug_m3_per_age_hour"])
