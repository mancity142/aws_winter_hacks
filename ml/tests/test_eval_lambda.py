"""Tests for the /v1/eval route and eval contexts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from airwindow_ml.api_contexts import AwsEvalContext, LocalEvalContext
from airwindow_ml.http import parse_body
from lambdas.eval.handler import build_scorecard, handle_eval, lambda_handler

FIXED_NOW = "2026-12-18T02:00:00Z"


def sample_items() -> list[dict]:
    return [
        {"PK": "EVAL#fc-0.3.0", "SK": "METRIC#2026-12-18#forecast_mae",
         "model_version": "fc-0.3.0", "date": "2026-12-18", "name": "forecast_mae",
         "value": 9.64, "unit": "ug/m3"},
        {"PK": "EVAL#fc-0.3.0", "SK": "METRIC#2026-12-18#loso_mae",
         "model_version": "fc-0.3.0", "date": "2026-12-18", "name": "loso_mae",
         "value": 7.89, "unit": "ug/m3"},
        {"PK": "EVAL#fc-0.3.0", "SK": "METRIC#2026-12-17#forecast_mae",
         "model_version": "fc-0.3.0", "date": "2026-12-17", "name": "forecast_mae",
         "value": 10.1, "unit": "ug/m3"},
        {"PK": "EVAL#fc-0.2.0", "SK": "METRIC#2026-12-10#forecast_mae",
         "model_version": "fc-0.2.0", "date": "2026-12-10", "name": "forecast_mae",
         "value": 12.3, "unit": "ug/m3"},
    ]


def test_build_scorecard_groups_versions_and_latest_date():
    payload = build_scorecard(
        sample_items(), "corr-1", "2026-12-18T02:00:00Z"
    )
    assert payload["schema_version"] == "1.0"
    assert payload["correlation_id"] == "corr-1"
    assert payload["as_of"] == "2026-12-18T02:00:00Z"
    scorecards = {card["model_version"]: card for card in payload["scorecards"]}
    assert set(scorecards) == {"fc-0.2.0", "fc-0.3.0"}
    latest = scorecards["fc-0.3.0"]
    assert latest["dates"] == ["2026-12-17", "2026-12-18"]
    assert latest["latest_date"] == "2026-12-18"
    assert latest["latest"] == {"forecast_mae": 9.64, "loso_mae": 7.89}
    assert len(latest["metrics"]) == 2
    assert all(metric["date"] == "2026-12-18" for metric in latest["metrics"])
    assert scorecards["fc-0.2.0"]["latest"] == {"forecast_mae": 12.3}


def test_local_eval_context_reads_nightly_artifact(tmp_path):
    artifact = tmp_path / "nightly_metrics.json"
    artifact.write_text(json.dumps({"eval_items": sample_items()}), encoding="utf-8")
    ctx = LocalEvalContext(artifact, correlation_id="local-corr", now=FIXED_NOW)
    items = ctx.load_eval_items()
    assert len(items) == 4
    assert items[0]["name"] == "forecast_mae"
    response = handle_eval({}, ctx)
    assert response["statusCode"] == 200
    payload = parse_body(response)
    assert payload["correlation_id"] == "local-corr"
    assert payload["as_of"] == FIXED_NOW
    assert payload["scorecards"][1]["model_version"] == "fc-0.3.0"
    assert payload["scorecards"][1]["latest"]["forecast_mae"] == 9.64


def test_local_eval_context_missing_file_returns_empty(tmp_path):
    ctx = LocalEvalContext(tmp_path / "missing.json", correlation_id="c")
    assert ctx.load_eval_items() == []
    response = handle_eval({}, ctx)
    assert response["statusCode"] == 404
    assert parse_body(response)["error"] == "no_eval_metrics"


def test_aws_eval_context_paginates_and_parses_items():
    items = sample_items()

    def to_dynamo(item: dict) -> dict:
        return {
            "PK": {"S": item["PK"]},
            "SK": {"S": item["SK"]},
            "model_version": {"S": item["model_version"]},
            "date": {"S": item["date"]},
            "name": {"S": item["name"]},
            "value": {"N": repr(float(item["value"]))},
            "unit": {"S": item["unit"]},
        }

    class PagedDynamo:
        def __init__(self):
            self.calls = 0

        def scan(self, **kwargs):
            self.calls += 1
            values = kwargs["ExpressionAttributeValues"]
            assert values[":pk"]["S"] == "EVAL#"
            assert values[":sk"]["S"] == "METRIC#"
            if "ExclusiveStartKey" not in kwargs:
                return {"Items": [to_dynamo(item) for item in items[:2]],
                        "LastEvaluatedKey": {"PK": {"S": "cursor"}}}
            return {"Items": [to_dynamo(item) for item in items[2:]]}

    fake = PagedDynamo()
    ctx = AwsEvalContext(
        table_name="AirWindow", dynamo_client=fake, correlation_id="aws-corr", now=FIXED_NOW
    )
    loaded = ctx.load_eval_items()
    assert fake.calls == 2
    assert len(loaded) == 4
    assert loaded[0]["PK"] == "EVAL#fc-0.3.0"
    assert loaded[0]["value"] == 9.64
    assert loaded[3]["model_version"] == "fc-0.2.0"
    response = handle_eval({}, ctx)
    assert response["statusCode"] == 200
    assert parse_body(response)["scorecards"][1]["latest"]["loso_mae"] == 7.89


def test_lambda_handler_with_local_file(city, tmp_path, monkeypatch):
    artifact = tmp_path / "nightly_metrics.json"
    artifact.write_text(json.dumps({"eval_items": sample_items()}), encoding="utf-8")
    monkeypatch.setenv("EVAL_LOCAL_FILE", str(artifact))
    monkeypatch.setenv("LOCAL_NOW", FIXED_NOW)
    monkeypatch.setenv("CORRELATION_ID", "env-eval")
    response = lambda_handler({"rawPath": "/v1/eval"})
    assert response["statusCode"] == 200
    payload = parse_body(response)
    assert payload["correlation_id"] == "env-eval"
    assert payload["as_of"] == FIXED_NOW
    assert any(card["model_version"] == "fc-0.3.0" for card in payload["scorecards"])


def test_committed_scorecard_matches_committed_nightly_artifact():
    """The offline eval route serves exactly the metrics in the nightly artifact."""
    reports = Path(__file__).resolve().parents[2] / "docs" / "reports"
    nightly_path = reports / "nightly_metrics.json"
    if not nightly_path.exists():
        pytest.skip("nightly_metrics.json not generated yet")
    nightly = json.loads(nightly_path.read_text(encoding="utf-8"))
    ctx = LocalEvalContext(nightly_path, correlation_id="c", now=FIXED_NOW)
    payload = build_scorecard(ctx.load_eval_items(), "c", FIXED_NOW)
    card = next(c for c in payload["scorecards"]
                if c["model_version"] == nightly["model_version"])
    assert card["latest_date"] == nightly["run_date"]
    for name, metric in nightly["metrics"].items():
        assert card["latest"][name] == pytest.approx(metric["value"])
