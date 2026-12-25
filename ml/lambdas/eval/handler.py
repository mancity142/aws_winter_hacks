"""Eval Lambda (Member B, deliverable B6).

Route GET /v1/eval serves the live scorecard from DynamoDB EVAL# metric items
(or from the offline nightly metrics artifact in local mode). Values come from
the nightly Fargate job and match docs/eval_report.md.
"""

from __future__ import annotations

import os
from typing import Any

from airwindow_ml.api_contexts import AwsEvalContext, LocalEvalContext
from airwindow_ml.http import json_response
from airwindow_ml.timeutil import iso_z


def _correlation_id(event: dict[str, Any], ctx: Any) -> str:
    headers = event.get("headers") if isinstance(event.get("headers"), dict) else {}
    return str(
        event.get("correlation_id")
        or headers.get("x-correlation-id")
        or headers.get("X-Correlation-Id")
        or ctx.correlation_id
    )


def build_scorecard(
    eval_items: list[dict[str, Any]], correlation_id: str, generated_at: Any
) -> dict[str, Any]:
    """Group EVAL# metrics by model version and date into a scorecard payload."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in eval_items:
        grouped.setdefault(str(item["model_version"]), []).append(item)
    scorecards: list[dict[str, Any]] = []
    for model_version in sorted(grouped):
        items = sorted(grouped[model_version], key=lambda m: (m["date"], m["name"]))
        dates = sorted({str(item["date"]) for item in items})
        latest_date = dates[-1]
        metrics = [
            {
                "name": item["name"],
                "value": item["value"],
                "unit": item["unit"],
                "date": item["date"],
            }
            for item in items
            if item["date"] == latest_date
        ]
        scorecards.append(
            {
                "model_version": model_version,
                "dates": dates,
                "latest_date": latest_date,
                "metrics": metrics,
                "latest": {metric["name"]: metric["value"] for metric in metrics},
            }
        )
    return {
        "schema_version": "1.0",
        "as_of": iso_z(generated_at),
        "correlation_id": correlation_id,
        "scorecards": scorecards,
    }


def handle_eval(event: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """GET /v1/eval."""
    correlation_id = _correlation_id(event, ctx)
    items = ctx.load_eval_items()
    if not items:
        return json_response(
            404, {"error": "no_eval_metrics", "correlation_id": correlation_id}
        )
    payload = build_scorecard(items, correlation_id, ctx.now())
    return json_response(200, payload)


def lambda_handler(event: dict[str, Any] | None = None, context: Any = None) -> dict[str, Any]:
    """AWS Lambda entry point. Set EVAL_LOCAL_FILE for offline runs."""
    event = event or {}
    if os.environ.get("EVAL_LOCAL_FILE"):
        ctx: Any = LocalEvalContext.from_env()
    else:
        ctx = AwsEvalContext.from_env()
    return handle_eval(event, ctx)
