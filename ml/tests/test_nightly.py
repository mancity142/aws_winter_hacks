"""Tests for B5: nightly evaluation/retraining job, S3 and DynamoDB publishers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from airwindow_ml.backfill import run_backfill
from airwindow_ml.config import FORECAST_MODEL_VERSION
from airwindow_ml.forecast import QuantileForecaster
from jobs.nightly import (
    NightlySettings,
    build_eval_items,
    collect_eval_metrics,
    dataset_version_from_dir,
    download_dataset_from_s3,
    resolve_dataset_version,
    run_aws_nightly,
    run_local_nightly,
    settings_from_env,
    simplify_eval_items,
    upload_models_to_s3,
    write_eval_metrics,
)

RUN_DATE = "2026-12-18"


def fake_calibration() -> dict:
    return {
        "calibration": {"q80": 0.556, "model_version": "est-0.4.0"},
        "metrics": {
            "in_sample": {"coverage80": 0.7998},
            "holdout": {
                "mae": 7.89,
                "mae_nearest_baseline": 11.1,
                "skill_vs_nearest_pct": 28.94,
                "coverage80": 0.7682,
                "mean_interval_width": 23.76,
            },
            "holdout_trust_bands": {
                "high": {"mae": 7.44},
                "medium": {"mae": 7.93},
                "low": {"mae": 8.18},
            },
        },
        "ablation": {"delta_mae_holdout_pct": 8.47},
    }


def fake_backtest() -> dict:
    return {
        "n_predictions": 144,
        "overall": {
            "model": {"mae": 9.67, "pinball": 2.991, "coverage80": 0.7821},
            "persistence": {"mae": 34.24, "pinball": 17.118},
            "climatology": {"mae": 26.95, "pinball": 13.476},
            "cams": {"mae": 15.4, "pinball": 7.7},
            "skill": {
                "mae_vs_persistence_pct": 71.76,
                "mae_vs_climatology_pct": 64.12,
                "mae_vs_cams_pct": 37.21,
                "pinball_vs_persistence_pct": 82.53,
                "pinball_vs_cams_pct": 61.16,
            },
        },
    }


def test_collect_eval_metrics_and_items():
    metrics = collect_eval_metrics(
        fake_calibration(), fake_backtest(), {"training_rows": 50000}
    )
    names = {metric["name"] for metric in metrics}
    assert {"loso_mae", "loso_coverage80_holdout", "forecast_mae", "forecast_pinball",
            "trust_low_mae", "ablation_time_alignment_mae_delta_pct",
            "forecast_training_rows"} <= names
    by_name = {metric["name"]: metric for metric in metrics}
    assert by_name["loso_mae"]["value"] == 7.89
    assert by_name["loso_mae"]["unit"] == "ug/m3"
    assert by_name["forecast_mae"]["value"] == 9.67

    items = build_eval_items(metrics, "fc-0.3.0", RUN_DATE, "corr-1", "v1.0.0")
    assert len(items) == len(metrics)
    sample = items[0]
    assert sample["PK"]["S"] == "EVAL#fc-0.3.0"
    assert sample["SK"]["S"].startswith(f"METRIC#{RUN_DATE}#")
    assert sample["correlation_id"]["S"] == "corr-1"
    assert sample["dataset_version"]["S"] == "v1.0.0"
    assert sample["model_version"]["S"] == "fc-0.3.0"
    assert sample["estimate_model_version"]["S"] == "est-0.4.0"
    by_sk = {item["SK"]["S"]: item for item in items}
    mae_item = by_sk[f"METRIC#{RUN_DATE}#loso_mae"]
    assert float(mae_item["value"]["N"]) == pytest.approx(7.89)
    plain = simplify_eval_items(items)
    assert plain[0]["PK"] == "EVAL#fc-0.3.0"
    assert isinstance(plain[0]["value"], float)


def test_collect_eval_metrics_skips_missing_values():
    calibration = fake_calibration()
    calibration["metrics"]["holdout_trust_bands"]["low"]["mae"] = None
    calibration["ablation"]["delta_mae_holdout_pct"] = None
    metrics = collect_eval_metrics(calibration, fake_backtest(), {})
    names = {metric["name"] for metric in metrics}
    assert "trust_low_mae" not in names
    assert "ablation_time_alignment_mae_delta_pct" not in names
    assert "loso_mae" in names


def test_write_eval_metrics_is_idempotent():
    class FakeDynamo:
        def __init__(self):
            self.items = {}

        def put_item(self, TableName, Item, ConditionExpression):
            assert TableName == "AirWindow"
            assert ConditionExpression == "attribute_not_exists(PK) AND attribute_not_exists(SK)"
            key = (Item["PK"]["S"], Item["SK"]["S"])
            if key in self.items:
                error = RuntimeError("duplicate")
                error.response = {"Error": {"Code": "ConditionalCheckFailedException"}}
                raise error
            self.items[key] = Item

    items = build_eval_items(
        [{"name": "forecast_mae", "value": 9.67, "unit": "ug/m3"},
         {"name": "loso_mae", "value": 7.89, "unit": "ug/m3"}],
        "fc-0.3.0", RUN_DATE, "corr-1", "v1.0.0",
    )
    fake = FakeDynamo()
    first = write_eval_metrics(fake, "AirWindow", items)
    assert first == {"written": 2, "skipped": 0, "total": 2}
    second = write_eval_metrics(fake, "AirWindow", items)
    assert second == {"written": 0, "skipped": 2, "total": 2}
    assert set(fake.items) == {
        ("EVAL#fc-0.3.0", f"METRIC#{RUN_DATE}#forecast_mae"),
        ("EVAL#fc-0.3.0", f"METRIC#{RUN_DATE}#loso_mae"),
    }


def test_s3_download_and_model_upload_with_fakes(tmp_path, city):
    class FakeS3:
        def __init__(self):
            self.objects = {}
            self.pages = []
            self.token = "t1"

        def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
            keys = sorted(
                key for (bucket, key) in self.objects
                if bucket == Bucket and key.startswith(Prefix)
            )
            if not ContinuationToken:
                return {"Contents": [{"Key": k} for k in keys[:1]], "IsTruncated": True,
                        "NextContinuationToken": self.token}
            return {"Contents": [{"Key": k} for k in keys[1:]], "IsTruncated": False}

        def get_object(self, Bucket, Key):
            data = self.objects[(Bucket, Key)]

            class Body:
                def read(self_inner):
                    return data

            return {"Body": Body()}

        def put_object(self, Bucket, Key, Body, ContentType):
            self.objects[(Bucket, Key)] = Body
            self.pages.append((Key, ContentType))

    fake = FakeS3()
    for name, data in {"manifest.json": b"{}", "readings.csv.gz": b"data"}.items():
        fake.objects[("datasets", f"raw/datasets/dataset_version=v1.0.0/{name}")] = data
    dest = download_dataset_from_s3(
        fake, "datasets", "raw/datasets", "v1.0.0", tmp_path / "download"
    )
    assert (dest / "manifest.json").read_bytes() == b"{}"
    assert (dest / "readings.csv.gz").read_bytes() == b"data"

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "metadata.json").write_text("{}", encoding="utf-8")
    (model_dir / "model_q050.txt").write_text("tree", encoding="utf-8")
    uploaded = upload_models_to_s3(fake, model_dir, "models-bucket", "fc-0.3.0")
    assert "s3://models-bucket/models/fc-0.3.0/metadata.json" in uploaded
    assert "s3://models-bucket/models/fc-0.3.0/model_q050.txt" in uploaded
    content_types = dict(fake.pages)
    assert content_types["models/fc-0.3.0/metadata.json"] == "application/json"
    assert content_types["models/fc-0.3.0/model_q050.txt"] == "application/octet-stream"

    with pytest.raises(FileNotFoundError):
        download_dataset_from_s3(fake, "datasets", "raw/datasets", "v9.9.9", tmp_path / "x")


def test_dataset_version_from_dir_reads_manifest(tmp_path):
    dataset_dir = tmp_path / "dataset_version=v9.9.9"
    dataset_dir.mkdir()
    assert dataset_version_from_dir(dataset_dir) == "v9.9.9"
    (dataset_dir / "manifest.json").write_text(
        json.dumps({"dataset_version": "v8.8.8", "source": "live"}), encoding="utf-8"
    )
    assert dataset_version_from_dir(dataset_dir) == "v8.8.8"
    assert dataset_version_from_dir(tmp_path) is None


def test_resolve_dataset_version_prefers_cli_then_local_manifest_then_env(tmp_path):
    dataset_dir = tmp_path / "dataset_version=v9.9.9"
    dataset_dir.mkdir()
    assert resolve_dataset_version("local", "v-cli", dataset_dir, "v-env") == "v-cli"
    assert resolve_dataset_version("local", None, dataset_dir, "v-env") == "v9.9.9"
    (dataset_dir / "manifest.json").write_text(
        json.dumps({"dataset_version": "v8.8.8", "source": "live"}), encoding="utf-8"
    )
    assert resolve_dataset_version("local", None, dataset_dir, "v-env") == "v8.8.8"
    assert resolve_dataset_version("aws", None, dataset_dir, "v-env") == "v-env"
    assert resolve_dataset_version("aws", "v-cli", dataset_dir, "v-env") == "v-cli"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("DATASET_VERSION", "v2.0.0")
    monkeypatch.setenv("DATASET_BUCKET", "raw-bucket")
    monkeypatch.setenv("MODELS_BUCKET", "models-bucket")
    monkeypatch.setenv("DYNAMO_TABLE", "AirWindow")
    monkeypatch.setenv("FORECAST_ROUNDS", "80")
    monkeypatch.setenv("BACKTEST_ORIGINS", "2")
    settings = settings_from_env()
    assert settings.dataset_version == "v2.0.0"
    assert settings.dataset_bucket == "raw-bucket"
    assert settings.models_bucket == "models-bucket"
    assert settings.rounds == 80
    assert settings.backtest_origins == 2
    assert settings.correlation_id == "nightly-v2.0.0"


def test_local_nightly_end_to_end(city, tmp_path):
    dataset_result = run_backfill(
        city, "2026-11-10", "2026-11-24", version="v-nightly",
        source="synthetic", out_dir=tmp_path / "data",
    )
    settings = NightlySettings(
        dataset_version="v-nightly",
        model_version=FORECAST_MODEL_VERSION,
        correlation_id="nightly-test",
        run_date=RUN_DATE,
        backtest_origins=1,
        backtest_step_days=2,
        rounds=20,
    )
    output_dir = tmp_path / "out"
    metrics_out = tmp_path / "metrics" / "nightly_metrics.json"
    summary = run_local_nightly(
        city, dataset_result.output_dir, output_dir, settings, metrics_out=metrics_out
    )
    assert summary["mode"] == "local"
    assert summary["run_date"] == RUN_DATE
    assert summary["metrics_count"] > 15
    assert "forecast_mae" in summary["metrics"]
    assert "loso_mae" in summary["metrics"]

    model_dir = output_dir / "models" / FORECAST_MODEL_VERSION
    assert (model_dir / "metadata.json").exists()
    assert (model_dir / "model_q050.txt").exists()
    loaded = QuantileForecaster.load(model_dir)
    assert loaded.model_version == FORECAST_MODEL_VERSION

    payload = json.loads(metrics_out.read_text(encoding="utf-8"))
    assert payload["run_date"] == RUN_DATE
    assert payload["dataset_version"] == "v-nightly"
    assert payload["dataset_source"] == "synthetic"
    assert payload["correlation_id"] == "nightly-test"
    assert payload["metrics"]["forecast_mae"]["unit"] == "ug/m3"
    pks = {item["PK"] for item in payload["eval_items"]}
    assert pks == {f"EVAL#{FORECAST_MODEL_VERSION}"}
    assert all(item["SK"].startswith(f"METRIC#{RUN_DATE}#") for item in payload["eval_items"])
    assert (output_dir / "loso_calibration.json").exists()
    assert (output_dir / "forecast_backtest.json").exists()


def test_aws_nightly_with_fake_clients(city, tmp_path, monkeypatch):
    dataset_result = run_backfill(
        city, "2026-11-10", "2026-11-24", version="v-aws",
        source="synthetic", out_dir=tmp_path / "seed",
    )
    monkeypatch.setenv("CITY_CONFIG", str(Path(__file__).resolve().parents[1] / "configs"
                                                 / "pilot_city.json"))

    class FakeS3:
        def __init__(self):
            self.objects = {}
            self.puts = []

        def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
            keys = sorted(
                key for (bucket, key) in self.objects
                if bucket == Bucket and key.startswith(Prefix)
            )
            return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

        def get_object(self, Bucket, Key):
            data = self.objects[(Bucket, Key)]

            class Body:
                def read(self_inner):
                    return data

            return {"Body": Body()}

        def put_object(self, Bucket, Key, Body, ContentType):
            self.objects[(Bucket, Key)] = Body
            self.puts.append((Bucket, Key, ContentType))

    class FakeDynamo:
        def __init__(self):
            self.items = {}

        def put_item(self, TableName, Item, ConditionExpression):
            key = (Item["PK"]["S"], Item["SK"]["S"])
            if key in self.items:
                error = RuntimeError("duplicate")
                error.response = {"Error": {"Code": "ConditionalCheckFailedException"}}
                raise error
            self.items[key] = Item

    fake_s3 = FakeS3()
    for path in dataset_result.output_dir.iterdir():
        if path.is_file():
            fake_s3.objects[
                ("raw-bucket", f"raw/datasets/dataset_version=v-aws/{path.name}")
            ] = path.read_bytes()
    fake_dynamo = FakeDynamo()
    settings = NightlySettings(
        dataset_version="v-aws",
        correlation_id="nightly-aws",
        run_date=RUN_DATE,
        dataset_bucket="raw-bucket",
        models_bucket="models-bucket",
        table_name="AirWindow",
        backtest_origins=1,
        backtest_step_days=2,
        rounds=20,
        region="ap-south-1",
    )
    summary = run_aws_nightly(
        settings, s3_client=fake_s3, dynamo_client=fake_dynamo, work_dir=tmp_path / "work"
    )
    assert summary["mode"] == "aws"
    assert summary["dynamodb"]["written"] == summary["metrics_count"]
    assert summary["dynamodb"]["skipped"] == 0
    assert all(key[0].startswith("EVAL#") for key in fake_dynamo.items)
    put_keys = [key for _, key, _ in fake_s3.puts]
    assert f"models/{FORECAST_MODEL_VERSION}/metadata.json" in put_keys
    assert f"models/{FORECAST_MODEL_VERSION}/model_q050.txt" in put_keys
    assert f"models/{FORECAST_MODEL_VERSION}/nightly_report.json" in put_keys

    # a rerun of the same day is idempotent: no duplicate metric items
    summary_again = run_aws_nightly(
        settings, s3_client=fake_s3, dynamo_client=fake_dynamo, work_dir=tmp_path / "work2"
    )
    assert summary_again["dynamodb"]["written"] == 0
    assert summary_again["dynamodb"]["skipped"] == summary["metrics_count"]


def test_aws_nightly_requires_buckets(city):
    with pytest.raises(ValueError):
        run_aws_nightly(NightlySettings())


def test_dockerfile_and_infra_template_exist():
    ml_root = Path(__file__).resolve().parents[1]
    dockerfile = (ml_root / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in dockerfile
    assert "jobs.nightly" in dockerfile
    template = (ml_root / "infra" / "nightly-stack.yaml").read_text(encoding="utf-8")
    assert "AWS::ECS::TaskDefinition" in template
    assert "AWS::Events::Rule" in template
    assert "AWS::ECR::Repository" in template
    assert "DeadLetterConfig" in template
    assert "cron(30 19 * * ? *)" in template


def test_build_packages_include_jobs_and_lambdas():
    """jobs, lambdas and airwindow_ml must ship inside the Docker image."""
    ml_root = Path(__file__).resolve().parents[1]
    from jobs.nightly import __file__ as nightly_file
    from lambdas.forecast.handler import __file__ as handler_file

    assert Path(nightly_file).resolve().is_relative_to(ml_root.resolve())
    assert Path(handler_file).resolve().is_relative_to(ml_root.resolve())
    pyproject = (ml_root / "pyproject.toml").read_text(encoding="utf-8")
    assert '"jobs*"' in pyproject and '"lambdas*"' in pyproject
