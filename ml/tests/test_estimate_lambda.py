"""Tests for the estimate route, scheduled QC-and-estimate handler and contexts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from airwindow_ml.api_contexts import (
    AwsEstimateContext,
    LocalEstimateContext,
    export_calibration_json,
)
from airwindow_ml.backfill import run_backfill
from airwindow_ml.config import ESTIMATE_MODEL_VERSION
from airwindow_ml.contracts import validate_estimate
from airwindow_ml.http import parse_body
from airwindow_ml.spatial import Calibration
from lambdas.qc_and_estimate.handler import (
    handle_estimate_request,
    handle_scheduled,
    lambda_handler,
)

FIXED_NOW = "2026-11-22T10:00:00Z"


@pytest.fixture(scope="module")
def local_dataset(city, tmp_path_factory):
    out = tmp_path_factory.mktemp("estimate-data")
    result = run_backfill(
        city, "2026-11-10", "2026-11-24", version="v-est",
        source="synthetic", out_dir=out,
    )
    return result


def make_local_context(city, local_dataset, tmp_path, now=FIXED_NOW, calibration_file=None):
    return LocalEstimateContext(
        city=city,
        dataset_dir=local_dataset.output_dir,
        calibration_file=calibration_file,
        now=now,
        output_path=tmp_path / "estimates.jsonl",
        correlation_id="ctx-est",
    )


def test_api_route_returns_valid_estimate_contract(city, local_dataset, tmp_path):
    ctx = make_local_context(city, local_dataset, tmp_path)
    event = {
        "rawPath": "/v1/grounds/g1/estimate",
        "pathParameters": {"id": "g1"},
        "headers": {"x-correlation-id": "api-corr"},
    }
    response = handle_estimate_request("g1", ctx, "api-corr")
    assert response["statusCode"] == 200
    payload = parse_body(response)
    validate_estimate(payload)
    assert payload["ground_id"] == "g1"
    assert payload["correlation_id"] == "api-corr"
    assert payload["as_of"] == FIXED_NOW
    assert payload["p10"] <= payload["pm25_mean"] <= payload["p90"]
    assert payload["data_age_min"] >= 0
    assert payload["model_version"] == ESTIMATE_MODEL_VERSION
    assert payload["contributors"]
    assert event["pathParameters"]["id"] == "g1"


def test_api_route_uses_calibrated_interval(city, local_dataset, tmp_path):
    calibration_file = tmp_path / "calibration.json"
    calibration = Calibration(q80=2.5, trust_high_width=5.0, trust_medium_width=10.0)
    export_calibration_json(calibration_file, calibration)
    ctx = make_local_context(city, local_dataset, tmp_path, calibration_file=calibration_file)
    plain = parse_body(handle_estimate_request("g1", ctx, "c1"))
    ctx_plain = make_local_context(city, local_dataset, tmp_path)
    uncalibrated = parse_body(handle_estimate_request("g1", ctx_plain, "c2"))
    width = plain["p90"] - plain["p10"]
    width_uncalibrated = uncalibrated["p90"] - uncalibrated["p10"]
    assert width > width_uncalibrated
    assert plain["trust"] in ("medium", "low")


def test_api_route_unknown_ground_and_missing_id(city, local_dataset, tmp_path):
    ctx = make_local_context(city, local_dataset, tmp_path)
    unknown = handle_estimate_request("g99", ctx, "c1")
    assert unknown["statusCode"] == 404
    assert parse_body(unknown)["error"] == "unknown_ground"
    missing = handle_estimate_request(None, ctx, "c2")
    assert missing["statusCode"] == 400
    assert parse_body(missing)["error"] == "missing_ground_id"


def test_api_route_insufficient_data(city, local_dataset, tmp_path):
    ctx = make_local_context(city, local_dataset, tmp_path, now="2027-01-30T00:00:00Z")
    response = handle_estimate_request("g1", ctx, "c-stale")
    assert response["statusCode"] == 503
    body = parse_body(response)
    assert body["error"] == "insufficient_data"
    assert body["correlation_id"] == "c-stale"


def test_scheduled_run_writes_all_grounds(city, local_dataset, tmp_path):
    ctx = make_local_context(city, local_dataset, tmp_path)
    result = handle_scheduled({"correlation_id": "sched-1"}, ctx)
    assert result["status"] == "ok"
    assert result["correlation_id"] == "sched-1"
    assert result["estimates_written"] == len(city.grounds)
    assert sorted(result["grounds"]) == sorted(g.ground_id for g in city.grounds)
    assert len(ctx.written) == len(city.grounds)
    for payload in ctx.written:
        validate_estimate(payload)
        assert payload["correlation_id"] == "sched-1"
        assert payload["as_of"] == result["as_of"]
    lines = (tmp_path / "estimates.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(city.grounds)
    assert json.loads(lines[0])["ground_id"] == "g1"


def test_scheduled_run_eventbridge_detail_and_as_of(city, local_dataset, tmp_path):
    ctx = make_local_context(city, local_dataset, tmp_path)
    result = handle_scheduled(
        {"detail": {"correlation_id": "eb-1"}, "as_of": "2026-11-22T09:00:00Z"}, ctx
    )
    assert result["correlation_id"] == "eb-1"
    assert result["as_of"] == "2026-11-22T09:00:00Z"
    assert all(payload["as_of"] == "2026-11-22T09:00:00Z" for payload in ctx.written)


def test_scheduled_run_no_data(city, local_dataset, tmp_path):
    ctx = make_local_context(city, local_dataset, tmp_path, now="2027-01-30T00:00:00Z")
    result = handle_scheduled({}, ctx)
    assert result["status"] == "no_data"
    assert result["estimates_written"] == 0
    assert ctx.written == []


def test_lambda_handler_dispatches_api_and_scheduled(city, local_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_DATASET_DIR", str(local_dataset.output_dir))
    monkeypatch.setenv("LOCAL_NOW", FIXED_NOW)
    monkeypatch.setenv("CORRELATION_ID", "env-corr")
    api_response = lambda_handler(
        {"rawPath": "/v1/grounds/g2/estimate", "pathParameters": {"id": "g2"}}
    )
    assert api_response["statusCode"] == 200
    payload = parse_body(api_response)
    validate_estimate(payload)
    assert payload["ground_id"] == "g2"
    assert payload["correlation_id"] == "env-corr"
    scheduled = lambda_handler({"detail": {"correlation_id": "sched-env"}})
    assert scheduled["status"] == "ok"
    assert scheduled["correlation_id"] == "sched-env"


def test_aws_estimate_context_reads_readings_and_writes_conditionally(city):
    class DuplicateItem(RuntimeError):
        def __init__(self):
            super().__init__("duplicate")
            self.response = {"Error": {"Code": "ConditionalCheckFailedException"}}

    class FakeDynamo:
        def __init__(self):
            self.items: dict[tuple[str, str], dict] = {}
            self.put_calls: list[dict] = []

        def query(self, **kwargs):
            pk = kwargs["ExpressionAttributeValues"][":pk"]["S"]
            matches = [
                item for (item_pk, sk), item in self.items.items()
                if item_pk == pk and sk.startswith("TS#")
            ]
            return {"Items": matches[: kwargs.get("Limit", 100)]}

        def put_item(self, TableName, Item, ConditionExpression, ExpressionAttributeValues=None):
            self.put_calls.append(
                {"Item": Item, "ConditionExpression": ConditionExpression,
                 "ExpressionAttributeValues": ExpressionAttributeValues}
            )
            key = (Item["PK"]["S"], Item["SK"]["S"])
            if ConditionExpression == "attribute_not_exists(PK) AND attribute_not_exists(SK)":
                if key in self.items:
                    raise DuplicateItem()
            elif "OR as_of < :as_of" in ConditionExpression:
                existing = self.items.get(key)
                new_as_of = ExpressionAttributeValues[":as_of"]["S"]
                if existing is not None and not (existing["as_of"]["S"] < new_as_of):
                    raise DuplicateItem()
            self.items[key] = Item

    class FakeS3:
        def __init__(self, calibration):
            self.calibration = calibration

        def get_object(self, Bucket, Key):
            data = json.dumps(self.calibration).encode("utf-8")

            class Body:
                def read(self_inner):
                    return data

            return {"Body": Body()}

    fake_dynamo = FakeDynamo()
    for station in city.stations:
        fake_dynamo.items[(f"STN#{station.station_id}", "TS#2026-11-22T09:00:00Z")] = {
            "PK": {"S": f"STN#{station.station_id}"},
            "SK": {"S": "TS#2026-11-22T09:00:00Z"},
            "ts": {"S": "2026-11-22T09:00:00Z"},
            "pm25": {"N": "145.5"},
            "source": {"S": "openaq"},
            "quality": {"N": "1.0"},
        }
    fake_s3 = FakeS3({"calibration": Calibration(q80=1.3).to_dict()})
    ctx = AwsEstimateContext(
        city=city,
        table_name="AirWindow",
        calibration_bucket="models-bucket",
        dynamo_client=fake_dynamo,
        s3_client=fake_s3,
        correlation_id="aws-corr",
        now_fn=lambda: pd.Timestamp("2026-11-22T09:30:00Z"),
    )
    readings = ctx.load_readings()
    assert len(readings) == len(city.stations)
    assert set(readings["station_id"]) == {s.station_id for s in city.stations}
    assert str(readings["ts"].dt.tz) == "UTC"
    assert readings["pm25"].iloc[0] == pytest.approx(145.5)
    assert ctx.load_calibration().q80 == pytest.approx(1.3)

    response = handle_estimate_request("g1", ctx, "aws-corr")
    assert response["statusCode"] == 200
    payload = parse_body(response)
    validate_estimate(payload)
    assert payload["data_age_min"] == 30
    assert payload["as_of"] == "2026-11-22T09:30:00Z"

    first = ctx.put_estimate(payload)
    assert first == {"history_written": True, "latest_written": True}
    history_key = ("GROUND#g1", "EST#2026-11-22T09:30:00Z")
    latest_key = ("GROUND#g1", "EST#LATEST")
    assert history_key in fake_dynamo.items
    assert latest_key in fake_dynamo.items
    history_calls = [
        call for call in fake_dynamo.put_calls
        if call["Item"]["SK"]["S"] == "EST#2026-11-22T09:30:00Z"
    ]
    assert history_calls[0]["ConditionExpression"] == (
        "attribute_not_exists(PK) AND attribute_not_exists(SK)"
    )
    latest_calls = [
        call for call in fake_dynamo.put_calls if call["Item"]["SK"]["S"] == "EST#LATEST"
    ]
    assert latest_calls[0]["ConditionExpression"] == (
        "attribute_not_exists(PK) OR as_of < :as_of"
    )

    # retrying the same payload writes nothing new
    retry = ctx.put_estimate(payload)
    assert retry == {"history_written": False, "latest_written": False}

    # a newer estimate updates EST#LATEST and adds a new history item
    newer = {**payload, "as_of": "2026-11-22T10:00:00Z", "pm25_mean": 150.0}
    updated = ctx.put_estimate(newer)
    assert updated == {"history_written": True, "latest_written": True}
    assert fake_dynamo.items[latest_key]["as_of"]["S"] == "2026-11-22T10:00:00Z"

    # an older estimate must not overwrite EST#LATEST
    older = {**payload, "as_of": "2026-11-22T09:00:00Z"}
    stale = ctx.put_estimate(older)
    assert stale["latest_written"] is False
    assert fake_dynamo.items[latest_key]["as_of"]["S"] == "2026-11-22T10:00:00Z"


def test_aws_estimate_context_handles_empty_readings(city):
    class EmptyDynamo:
        def query(self, **kwargs):
            return {"Items": []}

    ctx = AwsEstimateContext(
        city=city, table_name="AirWindow", dynamo_client=EmptyDynamo()
    )
    readings = ctx.load_readings()
    assert readings.empty
    response = handle_estimate_request("g1", ctx, "c1")
    assert response["statusCode"] == 503


def test_calibration_export_roundtrip(tmp_path):
    path = tmp_path / "nested" / "calibration.json"
    calibration = Calibration(q80=0.75, trust_high_width=22.0, trust_medium_width=40.0)
    export_calibration_json(path, calibration)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    loaded = Calibration.from_dict(raw)
    assert loaded.q80 == pytest.approx(0.75)
    assert loaded.trust_high_width == pytest.approx(22.0)
    assert loaded.trust_medium_width == pytest.approx(40.0)
