"""Tests for B4: features, quantile forecaster, backtest and contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from airwindow_ml.config import FORECAST_MODEL_VERSION
from airwindow_ml.contracts import validate_forecast
from airwindow_ml.estimates import compute_ground_estimates
from airwindow_ml.features import (
    FEATURE_COLUMNS,
    HORIZONS,
    TARGET_FEATURES,
    build_feature_frame,
    select_latest_issue,
    training_frame,
)
from airwindow_ml.forecast import (
    ForecasterParams,
    QuantileForecaster,
    build_forecast_payloads,
    forecast_metrics_summary,
    rolling_origin_backtest,
    train_final_model,
)
from airwindow_ml.qc import annotate_readings
from airwindow_ml.synthetic import generate_synthetic_dataset


@pytest.fixture(scope="module")
def window(city):
    dataset = generate_synthetic_dataset(city, "2026-10-20", "2026-11-12", seed=9)
    annotated = annotate_readings(dataset.readings)
    estimates = compute_ground_estimates(city, annotated)
    frame = training_frame(estimates, dataset.weather, dataset.cams, city)
    return {"dataset": dataset, "estimates": estimates, "frame": frame}


def test_feature_frame_has_expected_columns_and_horizons(city, window):
    frame = window["frame"]
    assert set(FEATURE_COLUMNS) <= set(frame.columns)
    assert set(frame["horizon"].astype(int)) == set(HORIZONS)
    assert set(frame["ground_id"]) == {g.ground_id for g in city.grounds}
    assert frame["target"].notna().all()
    assert frame[FEATURE_COLUMNS].notna().all().all()
    assert str(frame["issue_ts"].dt.tz) == "UTC"
    assert (frame["target_ts"] > frame["issue_ts"]).all()
    delta = (frame["target_ts"] - frame["issue_ts"]).dt.total_seconds() / 3600.0
    assert (delta == frame["horizon"]).all()


def test_target_matches_future_estimate(city, window):
    frame = window["frame"]
    estimates = window["estimates"]
    sample = frame.iloc[1000]
    future = estimates[
        (estimates["ground_id"] == sample["ground_id"])
        & (estimates["ts"] == sample["target_ts"])
    ]
    assert len(future) == 1
    assert future["pm25_mean"].iloc[0] == pytest.approx(sample["target"], rel=1e-6)


def test_feature_frame_keeps_future_unknown_targets(city, window):
    frame = build_feature_frame(
        window["estimates"], window["dataset"].weather, window["dataset"].cams, city
    )
    # the raw frame has target rows at the end with no future estimate yet
    end_issue = frame[frame["issue_ts"] == frame["issue_ts"].max()]
    assert end_issue["target"].isna().all()
    # the latest issue time with a complete, feature-ready 24-hour horizon set
    latest = select_latest_issue(frame)
    assert latest is not None
    issue_rows = frame[frame["issue_ts"] == latest]
    assert issue_rows["horizon"].nunique() == 24
    assert issue_rows[TARGET_FEATURES].notna().all().all()


def test_forecaster_monotone_and_roundtrip(tmp_path, window):
    frame = window["frame"]
    params = ForecasterParams(num_boost_round=25, num_threads=2)
    rows = frame[frame["issue_ts"] == frame["issue_ts"].max()]
    model = QuantileForecaster(params=params, model_version=FORECAST_MODEL_VERSION).fit(frame)
    predictions = model.predict_quantiles(rows)
    assert predictions.shape == (len(rows), 3)
    assert (predictions[:, 0] <= predictions[:, 1]).all()
    assert (predictions[:, 1] <= predictions[:, 2]).all()
    assert (predictions[:, 0] >= 0).all()

    directory = model.save(tmp_path / "model")
    loaded = QuantileForecaster.load(directory)
    assert loaded.model_version == FORECAST_MODEL_VERSION
    assert loaded.params.quantiles == params.quantiles
    np.testing.assert_allclose(loaded.predict_quantiles(rows), predictions, rtol=1e-6)


def test_train_final_model_and_payloads(tmp_path, city, window):
    frame = window["frame"]
    params = ForecasterParams(num_boost_round=25, num_threads=2)
    model, metadata = train_final_model(
        frame, tmp_path / "fc", model_version=FORECAST_MODEL_VERSION,
        dataset_version="v-test", params=params,
    )
    assert metadata["training_rows"] == len(frame)
    assert metadata["model_version"] == FORECAST_MODEL_VERSION
    assert (tmp_path / "fc" / "metadata.json").exists()

    issue_ts = select_latest_issue(frame)
    assert issue_ts is not None
    rows = frame[frame["issue_ts"] == issue_ts].sort_values(["ground_id", "horizon"])
    payloads = build_forecast_payloads(
        rows, model.predict_quantiles(rows), model.model_version, "run-fc-1"
    )
    assert len(payloads) == 24 * len(city.grounds)
    for payload in payloads:
        validate_forecast(payload)
        assert payload["correlation_id"] == "run-fc-1"
        assert payload["p10"] <= payload["p50"] <= payload["p90"]
        assert payload["issued_at"] == rows["issue_ts"].iloc[0].strftime("%Y-%m-%dT%H:%M:%SZ")
    for ground_id in {g.ground_id for g in city.grounds}:
        targets = sorted(p["target_ts"] for p in payloads if p["ground_id"] == ground_id)
        assert len(targets) == 24


def test_rolling_origin_backtest_beats_baselines(window):
    frame = window["frame"]
    params = ForecasterParams(num_boost_round=40, num_threads=2)
    report = rolling_origin_backtest(
        frame,
        model_version=FORECAST_MODEL_VERSION,
        dataset_version="v-test",
        n_origins=2,
        step_days=3,
        params=params,
    )
    overall = report["overall"]
    assert report["n_origins"] >= 1
    assert report["n_predictions"] > 24
    assert overall["beats_all_baselines"] is True
    assert overall["model"]["mae"] < overall["persistence"]["mae"]
    assert overall["model"]["mae"] < overall["climatology"]["mae"]
    assert overall["model"]["mae"] < overall["cams"]["mae"]
    assert overall["model"]["pinball"] < overall["persistence"]["pinball"]
    assert overall["model"]["pinball"] < overall["cams"]["pinball"]
    assert overall["skill"]["mae_vs_persistence_pct"] > 0
    assert len(report["per_horizon"]) == 24
    assert report["per_horizon"][0]["horizon_h"] == 1
    assert len(report["per_origin"]) == report["n_origins"]

    summary = forecast_metrics_summary(report)
    assert summary["forecast_mae"] == overall["model"]["mae"]
    assert summary["forecast_mae_skill_vs_cams_pct"] == overall["skill"]["mae_vs_cams_pct"]


def test_backtest_rejects_empty_frame():
    with pytest.raises(ValueError):
        rolling_origin_backtest(pd.DataFrame(columns=["issue_ts", "horizon", "target"]))


def test_forecaster_requires_minimum_rows():
    frame = pd.DataFrame({column: [1.0, 2.0] for column in FEATURE_COLUMNS})
    frame["target"] = [100.0, 110.0]
    with pytest.raises(ValueError):
        QuantileForecaster().fit(frame)
