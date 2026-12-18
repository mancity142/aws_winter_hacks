"""Forecast Lambda (Member B, deliverable B4).

Triggered by the hourly EventBridge schedule. Loads the quantile model from S3
(or a local directory in offline mode), builds features for the latest complete
issue time, predicts p10/p50/p90 for the next 24 hours per ground, validates
each Forecast contract payload and writes DynamoDB items with conditional writes.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

import pandas as pd

from airwindow_ml.config import CityConfig
from airwindow_ml.contexts import AwsForecastContext, LocalForecastContext
from airwindow_ml.contracts import validate_forecast
from airwindow_ml.features import HORIZONS, build_feature_frame, select_latest_issue
from airwindow_ml.forecast import QuantileForecaster, build_forecast_payloads
from airwindow_ml.timeutil import iso_z


class ForecastContext(Protocol):
    city: CityConfig
    correlation_id: str

    def load_model(self) -> QuantileForecaster: ...

    def load_estimates(self) -> pd.DataFrame: ...

    def load_weather(self) -> pd.DataFrame: ...

    def load_cams(self) -> pd.DataFrame: ...

    def put_forecast(self, payload: dict[str, Any]) -> Any: ...


def _correlation_id(event: dict[str, Any], ctx: ForecastContext) -> str:
    detail = event.get("detail") if isinstance(event.get("detail"), dict) else {}
    return str(
        event.get("correlation_id")
        or detail.get("correlation_id")
        or ctx.correlation_id
    )


def handle_scheduled(event: dict[str, Any], ctx: ForecastContext) -> dict[str, Any]:
    """Run one forecast cycle for every configured ground."""
    correlation_id = _correlation_id(event, ctx)
    model = ctx.load_model()
    features = build_feature_frame(
        ctx.load_estimates(), ctx.load_weather(), ctx.load_cams(), ctx.city
    )
    if features.empty:
        return {
            "status": "no_data",
            "reason": "empty feature frame",
            "forecasts_written": 0,
            "correlation_id": correlation_id,
        }
    issue_ts = select_latest_issue(features, horizon=len(HORIZONS), as_of=event.get("as_of"))
    if issue_ts is None:
        return {
            "status": "no_data",
            "reason": "no complete 24-hour issue time",
            "forecasts_written": 0,
            "correlation_id": correlation_id,
        }
    rows = features[features["issue_ts"] == issue_ts].sort_values(
        ["ground_id", "horizon"], kind="mergesort"
    )
    predictions = model.predict_quantiles(rows)
    payloads = build_forecast_payloads(rows, predictions, model.model_version, correlation_id)
    written = 0
    for payload in payloads:
        validate_forecast(payload)
        ctx.put_forecast(payload)
        written += 1
    return {
        "status": "ok",
        "issued_at": iso_z(issue_ts),
        "forecasts_written": written,
        "grounds": sorted({payload["ground_id"] for payload in payloads}),
        "model_version": model.model_version,
        "correlation_id": correlation_id,
    }


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """AWS Lambda entry point. Set LOCAL_DATASET_DIR for offline runs."""
    if event.get("source") == "manual" and os.environ.get("LOCAL_DATASET_DIR"):
        ctx: ForecastContext = LocalForecastContext.from_env()
    elif os.environ.get("LOCAL_DATASET_DIR"):
        ctx = LocalForecastContext.from_env()
    else:
        ctx = AwsForecastContext.from_env()
    return handle_scheduled(event or {}, ctx)
