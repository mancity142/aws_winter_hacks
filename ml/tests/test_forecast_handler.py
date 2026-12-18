"""Tests for the forecast Lambda handler and runtime contexts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from airwindow_ml.backfill import run_backfill
from airwindow_ml.config import FORECAST_MODEL_VERSION
from airwindow_ml.contexts import AwsForecastContext, conditional_put
from airwindow_ml.contracts import validate_forecast
from airwindow_ml.estimates import compute_ground_estimates
from airwindow_ml.features import select_latest_issue, training_frame
from airwindow_ml.forecast import ForecasterParams, train_final_model
from airwindow_ml.qc import annotate_readings
from airwindow_ml.synthetic import generate_synthetic_dataset
from lambdas.forecast.handler import handle_scheduled


class FakeForecastContext:
    def __init__(self, city, model, estimates, weather, cams, correlation_id="ctx-corr"):
        self.city = city
        self.model = model
        self._estimates = estimates
        self._weather = weather
        self._cams = cams
        self.correlation_id = correlation_id
        self.written: list[dict] = []

    def load_model(self):
        return self.model

    def load_estimates(self):
        return self._estimates

    def load_weather(self):
        return self._weather

    def load_cams(self):
        return self._cams

    def put_forecast(self, payload):
        self.written.append(payload)


@pytest.fixture(scope="module")
def trained(city, tmp_path_factory):
    dataset = generate_synthetic_dataset(city, "2026-11-10", "2026-11-24", seed=13)
    estimates = compute_ground_estimates(city, annotate_readings(dataset.readings))
    frame = training_frame(estimates, dataset.weather, dataset.cams, city)
    params = ForecasterParams(num_boost_round=25, num_threads=2)
    model_dir = tmp_path_factory.mktemp("model")
    model, _ = train_final_model(
        frame, model_dir, model_version=FORECAST_MODEL_VERSION, params=params
    )
    return {"model": model, "model_dir": model_dir, "estimates": estimates,
            "weather": dataset.weather, "cams": dataset.cams, "frame": frame}


def test_handle_scheduled_writes_valid_forecasts(city, trained):
    ctx = FakeForecastContext(
        city, trained["model"], trained["estimates"], trained["weather"], trained["cams"]
    )
    result = handle_scheduled({"correlation_id": "run-abc"}, ctx)
    assert result["status"] == "ok"
    assert result["correlation_id"] == "run-abc"
    assert result["model_version"] == FORECAST_MODEL_VERSION
    assert result["forecasts_written"] == 24 * len(city.grounds)
    assert len(ctx.written) == 24 * len(city.grounds)
    assert set(result["grounds"]) == {g.ground_id for g in city.grounds}
    for payload in ctx.written:
        validate_forecast(payload)
        assert payload["correlation_id"] == "run-abc"
        assert payload["issued_at"] == result["issued_at"]
    issued = pd.Timestamp(result["issued_at"])
    per_ground: dict[str, list[pd.Timestamp]] = {}
    for payload in ctx.written:
        per_ground.setdefault(payload["ground_id"], []).append(
            pd.Timestamp(payload["target_ts"])
        )
    for targets in per_ground.values():
        ordered = sorted(targets)
        assert len(ordered) == 24
        assert ordered[0] == issued + pd.Timedelta(hours=1)
        assert ordered[-1] == issued + pd.Timedelta(hours=24)


def test_handle_scheduled_reads_eventbridge_detail(city, trained):
    ctx = FakeForecastContext(
        city, trained["model"], trained["estimates"], trained["weather"], trained["cams"],
        correlation_id="ctx-corr",
    )
    result = handle_scheduled({"detail": {"correlation_id": "eb-corr"}}, ctx)
    assert result["correlation_id"] == "eb-corr"
    assert {p["correlation_id"] for p in ctx.written} == {"eb-corr"}


def test_handle_scheduled_as_of_override(city, trained):
    ctx = FakeForecastContext(
        city, trained["model"], trained["estimates"], trained["weather"], trained["cams"]
    )
    frame = trained["frame"]
    chosen = select_latest_issue(frame)
    assert chosen is not None
    result = handle_scheduled({"as_of": chosen.strftime("%Y-%m-%dT%H:%M:%SZ")}, ctx)
    assert result["status"] == "ok"
    assert result["issued_at"] == chosen.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_handle_scheduled_no_data(city, trained):
    empty_estimates = trained["estimates"].iloc[0:0]
    ctx = FakeForecastContext(
        city, trained["model"], empty_estimates, trained["weather"], trained["cams"]
    )
    result = handle_scheduled({}, ctx)
    assert result["status"] == "no_data"
    assert result["forecasts_written"] == 0
    assert ctx.written == []


def test_aws_forecast_context_reads_dynamodb_and_writes_conditionally(city, trained):
    class FakeDynamo:
        def __init__(self):
            self.items: dict[tuple[str, str], dict] = {}
            self.put_calls = 0

        def put_item(self, TableName, Item, ConditionExpression):
            self.put_calls += 1
            key = (Item["PK"]["S"], Item["SK"]["S"])
            if key in self.items:
                error = RuntimeError("conditional check failed")
                error.response = {"Error": {"Code": "ConditionalCheckFailedException"}}
                raise error
            self.items[key] = Item
            return {"ResponseMetadata": {"HTTPStatusCode": 200}}

        def query(self, **kwargs):
            pk = kwargs["ExpressionAttributeValues"][":pk"]["S"]
            matches = [
                item for (item_pk, sk), item in self.items.items()
                if item_pk == pk and sk.startswith("EST#")
            ]
            return {"Items": matches[: kwargs.get("Limit", 100)]}

    fake_dynamo = FakeDynamo()
    estimates = trained["estimates"]
    latest_ts = estimates["ts"].max()
    for ground in city.grounds:
        row = estimates[
            (estimates["ground_id"] == ground.ground_id) & (estimates["ts"] == latest_ts)
        ].iloc[0]
        fake_dynamo.put_item(
            TableName="AirWindow",
            Item={
                "PK": {"S": f"GROUND#{ground.ground_id}"},
                "SK": {"S": f"EST#{latest_ts.strftime('%Y-%m-%dT%H:%M:%SZ')}"},
                "ts": {"S": latest_ts.strftime("%Y-%m-%dT%H:%M:%SZ")},
                "pm25_mean": {"N": str(row["pm25_mean"])},
            },
            ConditionExpression="attribute_not_exists(PK) AND attribute_not_exists(SK)",
        )

    class FakeS3:
        def __init__(self, model_dir):
            self.model_dir = Path(model_dir)

        def list_objects_v2(self, Bucket, Prefix):
            return {
                "Contents": [
                    {"Key": f"{Prefix}/{path.name}"}
                    for path in sorted(self.model_dir.iterdir())
                ]
            }

        def get_object(self, Bucket, Key):
            name = Key.rsplit("/", 1)[-1]
            payload = (self.model_dir / name).read_bytes()

            class Body:
                def __init__(self, data):
                    self._data = data

                def read(self):
                    return self._data

            return {"Body": Body(payload)}

    ctx = AwsForecastContext(
        city=city,
        models_bucket="models-bucket",
        model_prefix=f"models/{FORECAST_MODEL_VERSION}",
        dataset_bucket="dataset-bucket",
        weather_key="latest/weather.csv.gz",
        cams_key="latest/cams.csv.gz",
        table_name="AirWindow",
        s3_client=FakeS3(trained["model_dir"]),
        dynamo_client=fake_dynamo,
        correlation_id="aws-corr",
    )
    loaded = ctx.load_model()
    assert loaded.model_version == FORECAST_MODEL_VERSION
    loaded_estimates = ctx.load_estimates()
    assert len(loaded_estimates) == len(city.grounds)
    assert str(loaded_estimates["ts"].dt.tz) == "UTC"

    payload = {
        "schema_version": "1.0",
        "ground_id": "g1",
        "issued_at": "2026-12-18T09:00:00Z",
        "target_ts": "2026-12-18T10:00:00Z",
        "p10": 90.0,
        "p50": 110.0,
        "p90": 140.0,
        "model_version": FORECAST_MODEL_VERSION,
        "correlation_id": "aws-corr",
    }
    assert ctx.put_forecast(payload) is True
    assert ctx.put_forecast(payload) is False  # retry does not duplicate
    stored = fake_dynamo.items[("GROUND#g1", "FCST#2026-12-18T09:00:00Z#2026-12-18T10:00:00Z")]
    assert json.loads(stored["payload"]["S"]) == payload
    assert stored["correlation_id"]["S"] == "aws-corr"


def test_conditional_put_reraises_other_errors():
    class BrokenDynamo:
        def put_item(self, **kwargs):
            raise RuntimeError("network down")

    with pytest.raises(RuntimeError):
        conditional_put(BrokenDynamo(), "AirWindow", {"PK": {"S": "x"}, "SK": {"S": "y"}})


def test_local_context_runs_forecast_end_to_end(city, tmp_path):
    from airwindow_ml.contexts import LocalForecastContext

    dataset_result = run_backfill(
        city, "2026-11-10", "2026-11-24", version="v-local",
        source="synthetic", out_dir=tmp_path / "data",
    )
    synthetic = generate_synthetic_dataset(city, "2026-11-10", "2026-11-24", seed=13)
    estimates = compute_ground_estimates(city, annotate_readings(synthetic.readings))
    frame = training_frame(estimates, synthetic.weather, synthetic.cams, city)
    params = ForecasterParams(num_boost_round=20, num_threads=2)
    model_dir = tmp_path / "model"
    train_final_model(frame, model_dir, params=params)

    output = tmp_path / "forecasts.jsonl"
    ctx = LocalForecastContext(
        city=city,
        dataset_dir=dataset_result.output_dir,
        model_dir=model_dir,
        output_path=output,
        correlation_id="local-corr",
    )
    result = handle_scheduled({"correlation_id": "local-run"}, ctx)
    assert result["status"] == "ok"
    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 24 * len(city.grounds)
    assert {p["correlation_id"] for p in lines} == {"local-run"}
    for payload in lines:
        validate_forecast(payload)
