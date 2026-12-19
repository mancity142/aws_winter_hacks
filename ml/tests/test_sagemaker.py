"""Tests for the SageMaker AI managed training job stretch deliverable."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from airwindow_ml.backfill import run_backfill
from airwindow_ml.forecast import QuantileForecaster
from airwindow_ml.sagemaker import (
    MAX_JOB_NAME_LENGTH,
    SageMakerTrainingSettings,
    build_training_job_request,
    dataset_s3_uri,
    default_job_name,
    promote_model_artifacts,
    run_sagemaker_training,
)
from jobs import train as train_job


def make_settings(**overrides) -> SageMakerTrainingSettings:
    base = {
        "role_arn": "arn:aws:iam::123456789012:role/airwindow-sagemaker-dev",
        "image_uri": "123456789012.dkr.ecr.ap-south-1.amazonaws.com/airwindow-nightly-dev:v1",
        "dataset_bucket": "raw-bucket",
        "models_bucket": "models-bucket",
        "job_name": "airwindow-train-test",
        "dataset_version": "v1.0.0",
        "model_version": "fc-0.3.0",
        "rounds": 80,
        "backtest_origins": 1,
        "correlation_id": "sm-test",
    }
    base.update(overrides)
    return SageMakerTrainingSettings(**base)


def model_tar_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class FakeS3:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}
        self.puts: list[tuple[str, str, str]] = []

    def get_object(self, Bucket, Key):
        try:
            data = self.objects[(Bucket, Key)]
        except KeyError as exc:
            error = RuntimeError("missing key")
            error.response = {"Error": {"Code": "NoSuchKey"}}
            raise error from exc

        class Body:
            def read(self_inner):
                return data

        return {"Body": Body()}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[(Bucket, Key)] = Body
        self.puts.append((Bucket, Key, ContentType))


class FakeSageMaker:
    def __init__(self, statuses: list[str]):
        self.statuses = list(statuses)
        self.created: dict | None = None
        self.describe_calls = 0

    def create_training_job(self, **kwargs):
        self.created = kwargs
        suffix = kwargs["TrainingJobName"]
        return {"TrainingJobArn": f"arn:aws:sagemaker:ap-south-1:1:training-job/{suffix}"}

    def describe_training_job(self, TrainingJobName):
        index = min(self.describe_calls, len(self.statuses) - 1)
        self.describe_calls += 1
        status = self.statuses[index]
        result = {"TrainingJobName": TrainingJobName, "TrainingJobStatus": status}
        if status == "Failed":
            result["FailureReason"] = "AlgorithmError: boom"
        return result


def test_default_job_name_and_validation():
    name = default_job_name("fc-0.3.0", datetime(2026, 12, 18, 10, 30, 0, tzinfo=UTC))
    assert name == "airwindow-train-fc-0-3-0-20261218-103000"
    assert len(name) <= MAX_JOB_NAME_LENGTH
    long_name = default_job_name("fc-" + "x" * 80)
    assert len(long_name) <= MAX_JOB_NAME_LENGTH
    assert long_name[-1].isalnum()

    settings = make_settings()
    assert dataset_s3_uri(settings) == (
        "s3://raw-bucket/raw/datasets/dataset_version=v1.0.0/"
    )
    with pytest.raises(ValueError, match="job_name"):
        build_training_job_request(make_settings(job_name="bad_name!"))
    with pytest.raises(ValueError, match="role_arn"):
        build_training_job_request(make_settings(role_arn=""))
    with pytest.raises(ValueError, match="instance_count"):
        build_training_job_request(make_settings(instance_count=2))
    with pytest.raises(ValueError, match="rounds"):
        build_training_job_request(make_settings(rounds=0))


def test_build_request_maps_channels_and_outputs():
    settings = make_settings(calibration_key="calibrations/loso_calibration.json")
    request = build_training_job_request(settings)
    assert request["TrainingJobName"] == "airwindow-train-test"
    assert request["RoleArn"].endswith("airwindow-sagemaker-dev")
    algorithm = request["AlgorithmSpecification"]
    assert algorithm["TrainingImage"] == settings.image_uri
    assert algorithm["TrainingInputMode"] == "File"
    assert algorithm["ContainerEntrypoint"] == ["python", "-m", "jobs.train"]
    args = algorithm["ContainerArguments"]
    assert args[args.index("--dataset-version") + 1] == "v1.0.0"
    assert args[args.index("--model-version") + 1] == "fc-0.3.0"
    assert args[args.index("--rounds") + 1] == "80"
    assert args[args.index("--backtest-origins") + 1] == "1"
    assert args[args.index("--correlation-id") + 1] == "sm-test"

    channels = {channel["ChannelName"]: channel for channel in request["InputDataConfig"]}
    assert set(channels) == {"train", "calibration"}
    train_source = channels["train"]["DataSource"]["S3DataSource"]
    assert train_source["S3Uri"] == "s3://raw-bucket/raw/datasets/dataset_version=v1.0.0/"
    assert train_source["S3DataType"] == "S3Prefix"
    calibration_uri = (
        channels["calibration"]["DataSource"]["S3DataSource"]["S3Uri"]
    )
    assert calibration_uri == "s3://raw-bucket/calibrations/loso_calibration.json"

    assert request["OutputDataConfig"]["S3OutputPath"] == (
        "s3://models-bucket/models/sagemaker"
    )
    assert request["ResourceConfig"]["InstanceType"] == "ml.m5.xlarge"
    assert request["ResourceConfig"]["InstanceCount"] == 1
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 3600}
    tags = {tag["Key"]: tag["Value"] for tag in request["Tags"]}
    assert tags["CorrelationId"] == "sm-test"
    assert tags["ModelVersion"] == "fc-0.3.0"

    without_calibration = build_training_job_request(make_settings())
    assert [c["ChannelName"] for c in without_calibration["InputDataConfig"]] == ["train"]


def test_run_training_job_polls_and_promotes():
    settings = make_settings()
    fake_s3 = FakeS3()
    artifact_key = (
        f"models/sagemaker/{settings.job_name}/output/model.tar.gz"
    )
    fake_s3.objects[("models-bucket", artifact_key)] = model_tar_bytes(
        {
            "metadata.json": b'{"model_version": "fc-0.3.0"}',
            "model_q010.txt": b"tree-010",
            "model_q050.txt": b"tree-050",
            "model_q090.txt": b"tree-090",
        }
    )
    fake_sm = FakeSageMaker(["InProgress", "Completed"])
    slept: list[float] = []
    summary = run_sagemaker_training(
        settings,
        sagemaker_client=fake_sm,
        s3_client=fake_s3,
        poll_seconds=5.0,
        sleep=slept.append,
    )
    assert fake_sm.describe_calls == 2
    assert slept == [5.0]
    assert fake_sm.created is not None
    assert fake_sm.created["TrainingJobName"] == settings.job_name
    assert summary["status"] == "Completed"
    assert summary["model_version"] == "fc-0.3.0"
    promoted = summary["promoted"]
    assert "s3://models-bucket/models/fc-0.3.0/metadata.json" in promoted
    assert "s3://models-bucket/models/fc-0.3.0/model_q050.txt" in promoted
    content_types = {key: content_type for _, key, content_type in fake_s3.puts}
    assert content_types["models/fc-0.3.0/metadata.json"] == "application/json"
    assert content_types["models/fc-0.3.0/model_q050.txt"] == "application/octet-stream"
    assert (
        fake_s3.objects[("models-bucket", "models/fc-0.3.0/model_q050.txt")]
        == b"tree-050"
    )

    failing = FakeSageMaker(["InProgress", "Failed"])
    with pytest.raises(RuntimeError, match="Failed"):
        run_sagemaker_training(
            settings,
            sagemaker_client=failing,
            s3_client=FakeS3(),
            sleep=lambda _: None,
        )
    assert failing.describe_calls == 2


def test_promote_requires_artifact_and_metadata():
    settings = make_settings()
    with pytest.raises(FileNotFoundError):
        promote_model_artifacts(FakeS3(), settings)
    broken_s3 = FakeS3()
    key = f"models/sagemaker/{settings.job_name}/output/model.tar.gz"
    broken_s3.objects[("models-bucket", key)] = model_tar_bytes({"notes.txt": b"x"})
    with pytest.raises(ValueError, match="metadata.json"):
        promote_model_artifacts(broken_s3, settings)


def test_train_entrypoint_local(city, tmp_path):
    dataset_result = run_backfill(
        city,
        "2026-11-10",
        "2026-11-24",
        version="v-sm",
        source="synthetic",
        out_dir=tmp_path / "data",
    )
    model_dir = tmp_path / "model"
    metrics_dir = tmp_path / "metrics"
    payload = train_job.train_and_save(
        city,
        dataset_result.output_dir,
        model_dir,
        metrics_dir,
        model_version="fc-sagemaker-test",
        rounds=10,
        backtest_origins=1,
        backtest_step_days=2,
        correlation_id="sm-test",
    )
    assert (model_dir / "metadata.json").exists()
    for filename in ("model_q010.txt", "model_q050.txt", "model_q090.txt"):
        assert (model_dir / filename).exists()
    loaded = QuantileForecaster.load(model_dir)
    assert loaded.model_version == "fc-sagemaker-test"
    assert loaded.dataset_version == "v-sm"
    assert payload["dataset_version"] == "v-sm"
    assert payload["schema_version"] == "1.0"
    assert payload["correlation_id"] == "sm-test"
    assert payload["metrics"]["forecast_training_rows"] > 500
    assert payload["metrics"]["forecast_mae"] > 0
    assert payload["metrics"]["forecast_pinball"] > 0
    assert payload["backtest_overall"]["model"]["mae"] > 0
    written = json.loads((metrics_dir / "training_metrics.json").read_text(encoding="utf-8"))
    assert written["model_version"] == "fc-sagemaker-test"
    assert written["metrics"] == payload["metrics"]


def test_train_cli_env_defaults(monkeypatch, tmp_path):
    dataset_dir = tmp_path / "dataset"
    model_dir = tmp_path / "model"
    metrics_dir = tmp_path / "metrics"
    calibration_dir = tmp_path / "calibration"
    calibration_dir.mkdir()
    calibration_path = calibration_dir / "loso_calibration.json"
    calibration_path.write_text('{"calibration": {"q80": 0.5}}', encoding="utf-8")
    monkeypatch.setenv("SM_CHANNEL_TRAIN", str(dataset_dir))
    monkeypatch.setenv("SM_CHANNEL_CALIBRATION", str(calibration_dir))
    monkeypatch.setenv("SM_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("SM_OUTPUT_DATA_DIR", str(metrics_dir))
    args = train_job._parse_args([])
    assert args.dataset_dir == str(dataset_dir)
    assert args.model_dir == str(model_dir)
    assert args.metrics_dir == str(metrics_dir)
    assert train_job._calibration_arg(None) == str(calibration_path)


def test_train_cli_mounted_channel_defaults(monkeypatch, tmp_path):
    input_root = tmp_path / "input"
    dataset_dir = input_root / "train"
    calibration_dir = input_root / "calibration"
    dataset_dir.mkdir(parents=True)
    calibration_dir.mkdir()
    calibration_path = calibration_dir / "calibration.json"
    calibration_path.write_text(
        '{"calibration": {"q80": 0.5}, "dataset_version": "v1.0.2"}', encoding="utf-8"
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    for name in (
        "SM_CHANNEL_TRAIN",
        "SM_CHANNEL_CALIBRATION",
        "SM_MODEL_DIR",
        "SM_OUTPUT_DATA_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(train_job, "SAGEMAKER_INPUT_DIR", input_root)
    monkeypatch.setattr(train_job, "SAGEMAKER_MODEL_DIR", model_dir)
    monkeypatch.setattr(train_job, "SAGEMAKER_OUTPUT_DIR", output_dir)
    args = train_job._parse_args([])
    assert args.dataset_dir == str(dataset_dir)
    assert args.model_dir == str(model_dir)
    assert args.metrics_dir == str(output_dir)
    assert train_job._calibration_arg(None) == str(calibration_path)


def test_launcher_dry_run_prints_request():
    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_sagemaker_training.py"
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run",
            "--role-arn",
            "arn:aws:iam::1:role/sm",
            "--image-uri",
            "1.dkr.ecr.ap-south-1.amazonaws.com/nightly:v1",
            "--dataset-bucket",
            "raw-bucket",
            "--models-bucket",
            "models-bucket",
            "--job-name",
            "airwindow-train-dryrun",
            "--dataset-version",
            "v1.0.0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    request = json.loads(completed.stdout)
    assert request["TrainingJobName"] == "airwindow-train-dryrun"
    assert request["OutputDataConfig"]["S3OutputPath"] == (
        "s3://models-bucket/models/sagemaker"
    )
    assert request["AlgorithmSpecification"]["ContainerEntrypoint"] == [
        "python",
        "-m",
        "jobs.train",
    ]


def test_sagemaker_stack_template_and_dockerfile():
    ml_root = Path(__file__).resolve().parents[1]
    template = (ml_root / "infra" / "sagemaker-stack.yaml").read_text(encoding="utf-8")
    assert "AWS::IAM::Role" in template
    assert "sagemaker.amazonaws.com" in template
    assert "AmazonEC2ContainerRegistryReadOnly" in template
    assert "/raw/datasets/*" in template
    assert "/models/*" in template
    assert "/aws/sagemaker/*" in template
    assert "SageMakerExecutionRoleArn" in template
    dockerfile = (ml_root / "Dockerfile").read_text(encoding="utf-8")
    assert "python -m jobs.train" in dockerfile
    assert "/opt/ml/model" in dockerfile
    assert "chown -R nightly:nightly /opt/ml" in dockerfile
    assert "ENTRYPOINT [\"python\", \"/app/entrypoint.py\"]" in dockerfile
    assert "USER nightly" not in dockerfile


def test_container_entrypoint_runs_command():
    script = Path(__file__).resolve().parents[1] / "entrypoint.py"
    completed = subprocess.run(
        [sys.executable, str(script), sys.executable, "-c", "print('entrypoint-ok')"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "entrypoint-ok"
    missing = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=False
    )
    assert missing.returncode == 2
