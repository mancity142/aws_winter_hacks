"""Managed SageMaker AI training job for the quantile forecaster (Member B stretch).

The training job reuses the Member B container image with a custom entrypoint
(``python -m jobs.train``). Inputs come from the versioned S3 dataset, model
artifacts go to the SageMaker output path, and this module promotes the
resulting ``model.tar.gz`` into ``models/<model_version>/`` so the forecast
Lambda can load it the same way as the nightly model.
"""

from __future__ import annotations

import io
import re
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import FORECAST_MODEL_VERSION

JOB_NAME_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
MAX_JOB_NAME_LENGTH = 63
TERMINAL_FAILURES = {"Failed", "Stopped"}


@dataclass(frozen=True)
class SageMakerTrainingSettings:
    """Inputs for one managed training job."""

    role_arn: str = ""
    image_uri: str = ""
    dataset_bucket: str = ""
    models_bucket: str = ""
    job_name: str = ""
    dataset_prefix: str = "raw/datasets"
    dataset_version: str = "v1.0.0"
    models_prefix: str = "models"
    model_version: str = FORECAST_MODEL_VERSION
    calibration_key: str | None = None
    instance_type: str = "ml.m5.xlarge"
    instance_count: int = 1
    volume_size_gb: int = 30
    max_runtime_seconds: int = 3600
    rounds: int = 150
    backtest_origins: int = 0
    backtest_step_days: int = 2
    correlation_id: str = "sagemaker-train"
    region: str | None = None

    def validate(self) -> None:
        missing = [
            name
            for name in ("role_arn", "image_uri", "dataset_bucket", "models_bucket", "job_name")
            if not getattr(self, name)
        ]
        if missing:
            raise ValueError(f"SageMaker training settings are missing: {', '.join(missing)}")
        if not JOB_NAME_PATTERN.match(self.job_name):
            raise ValueError(
                "job_name must be 1-63 characters of letters, digits and hyphens, "
                "starting and ending with a letter or digit"
            )
        if self.instance_count != 1:
            raise ValueError("SageMaker training supports instance_count=1 only")
        if self.rounds <= 0:
            raise ValueError("rounds must be positive")
        if self.backtest_origins < 0:
            raise ValueError("backtest_origins must be zero or positive")


def default_job_name(
    model_version: str = FORECAST_MODEL_VERSION, now: datetime | None = None
) -> str:
    """Stable SageMaker-safe job name unique to the second."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    version = re.sub(r"[^A-Za-z0-9-]+", "-", model_version).strip("-") or "model"
    name = f"airwindow-train-{version}-{stamp}"
    return name[:MAX_JOB_NAME_LENGTH].rstrip("-")


def _s3_join(*parts: str) -> str:
    return "/".join(part.strip("/") for part in parts if part and part.strip("/"))


def dataset_s3_uri(settings: SageMakerTrainingSettings) -> str:
    prefix = _s3_join(settings.dataset_prefix, f"dataset_version={settings.dataset_version}")
    return f"s3://{settings.dataset_bucket}/{prefix}/"


def output_s3_prefix(settings: SageMakerTrainingSettings) -> str:
    return _s3_join(settings.models_prefix, "sagemaker")


def artifact_key(settings: SageMakerTrainingSettings) -> str:
    return _s3_join(
        output_s3_prefix(settings), settings.job_name, "output", "model.tar.gz"
    )


def build_training_job_request(settings: SageMakerTrainingSettings) -> dict[str, Any]:
    """Build the boto3 ``create_training_job`` request without network calls."""
    settings.validate()
    arguments = [
        "--dataset-version",
        settings.dataset_version,
        "--model-version",
        settings.model_version,
        "--rounds",
        str(settings.rounds),
        "--backtest-origins",
        str(settings.backtest_origins),
        "--backtest-step-days",
        str(settings.backtest_step_days),
        "--correlation-id",
        settings.correlation_id,
    ]
    channels: list[dict[str, Any]] = [
        {
            "ChannelName": "train",
            "DataSource": {
                "S3DataSource": {
                    "S3DataType": "S3Prefix",
                    "S3Uri": dataset_s3_uri(settings),
                    "S3DataDistributionType": "FullyReplicated",
                }
            },
            "InputMode": "File",
        }
    ]
    if settings.calibration_key:
        channels.append(
            {
                "ChannelName": "calibration",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"s3://{settings.dataset_bucket}/"
                        f"{settings.calibration_key.lstrip('/')}",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "InputMode": "File",
            }
        )
    return {
        "TrainingJobName": settings.job_name,
        "RoleArn": settings.role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": settings.image_uri,
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["python", "-m", "jobs.train"],
            "ContainerArguments": arguments,
        },
        "InputDataConfig": channels,
        "OutputDataConfig": {
            "S3OutputPath": f"s3://{settings.models_bucket}/{output_s3_prefix(settings)}"
        },
        "ResourceConfig": {
            "InstanceType": settings.instance_type,
            "InstanceCount": settings.instance_count,
            "VolumeSizeInGB": settings.volume_size_gb,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": settings.max_runtime_seconds},
        "Tags": [
            {"Key": "Project", "Value": "ClearAirWindow"},
            {"Key": "Member", "Value": "B"},
            {"Key": "ModelVersion", "Value": settings.model_version},
            {"Key": "DatasetVersion", "Value": settings.dataset_version},
            {"Key": "CorrelationId", "Value": settings.correlation_id},
        ],
    }


def submit_training_job(settings: SageMakerTrainingSettings, sagemaker_client: Any) -> str:
    """Create the managed training job and return its name."""
    request = build_training_job_request(settings)
    sagemaker_client.create_training_job(**request)
    return settings.job_name


def wait_for_training_job(
    sagemaker_client: Any,
    job_name: str,
    *,
    poll_seconds: float = 15.0,
    timeout_seconds: float = 7200.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Poll ``describe_training_job`` until a terminal status is reached."""
    deadline = clock() + timeout_seconds
    while True:
        description = sagemaker_client.describe_training_job(TrainingJobName=job_name)
        status = description.get("TrainingJobStatus", "")
        if status == "Completed":
            return status
        if status in TERMINAL_FAILURES:
            reason = description.get("FailureReason") or "no failure reason reported"
            raise RuntimeError(f"SageMaker training job {job_name} {status}: {reason}")
        if clock() >= deadline:
            raise TimeoutError(f"SageMaker training job {job_name} timed out at status {status}")
        sleep(poll_seconds)


def promote_model_artifacts(
    s3_client: Any, settings: SageMakerTrainingSettings, job_name: str | None = None
) -> list[str]:
    """Extract ``model.tar.gz`` from the job output and upload it under models/<version>/."""
    name = job_name or settings.job_name
    key = _s3_join(output_s3_prefix(settings), name, "output", "model.tar.gz")
    try:
        response = s3_client.get_object(Bucket=settings.models_bucket, Key=key)
    except Exception as exc:  # botocore ClientError without importing botocore
        code = getattr(exc, "response", {}).get("Error", {}).get("Code")
        if code in {"NoSuchKey", "404", "NotFound"}:
            raise FileNotFoundError(
                f"SageMaker model artifact missing at s3://{settings.models_bucket}/{key}"
            ) from exc
        raise
    payload = response["Body"].read()
    with tempfile.TemporaryDirectory(prefix="airwindow-sm-model-") as tmp:
        target = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                name_only = Path(member.name).name
                if not name_only or name_only in {".", ".."} or member.name.startswith("/"):
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                (target / name_only).write_bytes(extracted.read())
        if not (target / "metadata.json").exists():
            raise ValueError("SageMaker model.tar.gz has no metadata.json")
        from jobs.nightly import upload_models_to_s3  # local import keeps module light

        return upload_models_to_s3(
            s3_client,
            target,
            settings.models_bucket,
            settings.model_version,
            settings.models_prefix,
        )


def run_sagemaker_training(
    settings: SageMakerTrainingSettings,
    *,
    sagemaker_client: Any = None,
    s3_client: Any = None,
    poll_seconds: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
    promote: bool = True,
) -> dict[str, Any]:
    """Submit a managed training job, wait for it and promote the model artifacts."""
    request = build_training_job_request(settings)
    if sagemaker_client is None or s3_client is None:
        import boto3  # lazy import so dry-run and tests need no AWS SDK

        sagemaker_client = sagemaker_client or boto3.client(
            "sagemaker", region_name=settings.region
        )
        s3_client = s3_client or boto3.client("s3", region_name=settings.region)
    sagemaker_client.create_training_job(**request)
    status = wait_for_training_job(
        sagemaker_client,
        settings.job_name,
        poll_seconds=poll_seconds,
        timeout_seconds=float(settings.max_runtime_seconds + 1800),
        sleep=sleep,
    )
    promoted = (
        promote_model_artifacts(s3_client, settings, settings.job_name) if promote else []
    )
    return {
        "status": status,
        "job_name": settings.job_name,
        "image_uri": settings.image_uri,
        "dataset_version": settings.dataset_version,
        "model_version": settings.model_version,
        "output_prefix": f"s3://{settings.models_bucket}/{output_s3_prefix(settings)}/",
        "model_artifact": f"s3://{settings.models_bucket}/{artifact_key(settings)}",
        "promoted": promoted,
        "correlation_id": settings.correlation_id,
    }


__all__ = [
    "MAX_JOB_NAME_LENGTH",
    "SageMakerTrainingSettings",
    "artifact_key",
    "build_training_job_request",
    "dataset_s3_uri",
    "default_job_name",
    "output_s3_prefix",
    "promote_model_artifacts",
    "run_sagemaker_training",
    "submit_training_job",
    "wait_for_training_job",
]
