"""qc-and-estimate Lambda (Member B, deliverables B2/B3/B6).

Two entry points share this handler:
    * Scheduled EventBridge event: run QC and estimate every ground at as_of,
      validate each Estimate contract and write GROUND#<id> / EST#<as_of> plus
      EST#LATEST with conditional writes.
    * HTTP API route GET /v1/grounds/{id}/estimate: compute the estimate live from
      recent readings and return the Estimate contract, or 503 when data is too
      old or missing. Every number carries uncertainty and data_age_min.
"""

from __future__ import annotations

import os
from typing import Any

from airwindow_ml.api_contexts import AwsEstimateContext, LocalEstimateContext
from airwindow_ml.contracts import validate_estimate
from airwindow_ml.http import json_response
from airwindow_ml.qc import annotate_readings
from airwindow_ml.spatial import build_station_series, estimate_ground
from airwindow_ml.timeutil import iso_z, to_utc


def _correlation_id(event: dict[str, Any], ctx: Any) -> str:
    headers = event.get("headers") if isinstance(event.get("headers"), dict) else {}
    detail = event.get("detail") if isinstance(event.get("detail"), dict) else {}
    return str(
        event.get("correlation_id")
        or detail.get("correlation_id")
        or headers.get("x-correlation-id")
        or headers.get("X-Correlation-Id")
        or ctx.correlation_id
    )


def _is_api_event(event: dict[str, Any]) -> bool:
    return any(key in event for key in ("pathParameters", "rawPath", "routeKey"))


def _ground_id_from_event(event: dict[str, Any]) -> str | None:
    params = event.get("pathParameters") or {}
    for key in ("id", "ground_id", "groundId"):
        if key in params and params[key]:
            return str(params[key])
    raw_path = event.get("rawPath") or event.get("path") or ""
    parts = [part for part in str(raw_path).split("/") if part]
    if len(parts) >= 3 and parts[0] == "v1" and parts[1] == "grounds":
        return parts[2]
    return None


def handle_estimate_request(
    ground_id: str | None, ctx: Any, correlation_id: str
) -> dict[str, Any]:
    """GET /v1/grounds/{id}/estimate."""
    if not ground_id:
        return json_response(
            400, {"error": "missing_ground_id", "correlation_id": correlation_id}
        )
    try:
        ground = ctx.city.ground(ground_id)
    except KeyError:
        return json_response(
            404,
            {"error": "unknown_ground", "ground_id": ground_id,
             "correlation_id": correlation_id},
        )
    readings = ctx.load_readings()
    if readings.empty:
        return json_response(
            503,
            {"error": "insufficient_data", "ground_id": ground_id,
             "reason": "no recent station readings", "correlation_id": correlation_id},
        )
    annotated = annotate_readings(readings)
    series_map = build_station_series(annotated, ctx.city)
    as_of = ctx.now()
    estimate = estimate_ground(
        ground_id,
        ground.lat,
        ground.lon,
        as_of,
        series_map,
        calibration=ctx.load_calibration(),
    )
    if estimate is None:
        return json_response(
            503,
            {"error": "insufficient_data", "ground_id": ground_id,
             "as_of": iso_z(as_of), "reason": "no station reading inside max age",
             "correlation_id": correlation_id},
        )
    payload = estimate.to_contract(correlation_id)
    validate_estimate(payload)
    return json_response(200, payload)


def handle_scheduled(event: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Scheduled QC and estimate run for every ground."""
    correlation_id = _correlation_id(event, ctx)
    as_of = to_utc(event["as_of"]) if event.get("as_of") else ctx.now()
    readings = ctx.load_readings()
    if readings.empty:
        return {
            "status": "no_data",
            "reason": "no recent station readings",
            "estimates_written": 0,
            "correlation_id": correlation_id,
        }
    annotated = annotate_readings(readings)
    series_map = build_station_series(annotated, ctx.city)
    calibration = ctx.load_calibration()
    written = 0
    grounds: list[str] = []
    for ground in ctx.city.grounds:
        estimate = estimate_ground(
            ground.ground_id,
            ground.lat,
            ground.lon,
            as_of,
            series_map,
            calibration=calibration,
        )
        if estimate is None:
            continue
        payload = estimate.to_contract(correlation_id)
        validate_estimate(payload)
        ctx.put_estimate(payload)
        written += 1
        grounds.append(ground.ground_id)
    return {
        "status": "ok" if written else "no_data",
        "as_of": iso_z(as_of),
        "estimates_written": written,
        "grounds": grounds,
        "model_version": calibration.model_version,
        "correlation_id": correlation_id,
    }


def lambda_handler(event: dict[str, Any] | None = None, context: Any = None) -> dict[str, Any]:
    """AWS Lambda entry point. Set LOCAL_DATASET_DIR for offline runs."""
    event = event or {}
    if os.environ.get("LOCAL_DATASET_DIR"):
        ctx: Any = LocalEstimateContext.from_env()
    else:
        ctx = AwsEstimateContext.from_env()
    if _is_api_event(event):
        return handle_estimate_request(
            _ground_id_from_event(event), ctx, _correlation_id(event, ctx)
        )
    return handle_scheduled(event, ctx)


__all__ = [
    "handle_estimate_request",
    "handle_scheduled",
    "lambda_handler",
]
