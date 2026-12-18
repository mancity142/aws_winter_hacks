"""Submit the managed SageMaker AI training job for the quantile forecaster.

Usage:
    python ml/scripts/run_sagemaker_training.py --dry-run
    SAGEMAKER_ROLE_ARN=... NIGHTLY_IMAGE_URI=... DATASET_BUCKET=... MODELS_BUCKET=... \
        python ml/scripts/run_sagemaker_training.py --dataset-version v1.0.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwindow_ml.config import FORECAST_MODEL_VERSION  # noqa: E402
from airwindow_ml.sagemaker import (  # noqa: E402
    SageMakerTrainingSettings,
    build_training_job_request,
    default_job_name,
    run_sagemaker_training,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-name", default=None)
    parser.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN", ""))
    parser.add_argument("--image-uri", default=os.environ.get("NIGHTLY_IMAGE_URI", ""))
    parser.add_argument("--dataset-bucket", default=os.environ.get("DATASET_BUCKET", ""))
    parser.add_argument("--dataset-version", default=os.environ.get("DATASET_VERSION", "v1.0.0"))
    parser.add_argument(
        "--dataset-prefix", default=os.environ.get("DATASET_PREFIX", "raw/datasets")
    )
    parser.add_argument("--models-bucket", default=os.environ.get("MODELS_BUCKET", ""))
    parser.add_argument("--models-prefix", default=os.environ.get("MODELS_PREFIX", "models"))
    parser.add_argument(
        "--model-version",
        default=os.environ.get("MODEL_VERSION", FORECAST_MODEL_VERSION),
    )
    parser.add_argument("--calibration-key", default=os.environ.get("CALIBRATION_KEY") or None)
    parser.add_argument(
        "--instance-type", default=os.environ.get("SAGEMAKER_INSTANCE", "ml.m5.xlarge")
    )
    parser.add_argument("--volume-size-gb", type=int, default=30)
    parser.add_argument("--max-runtime-seconds", type=int, default=3600)
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--backtest-origins", type=int, default=0)
    parser.add_argument("--backtest-step-days", type=int, default=2)
    parser.add_argument(
        "--correlation-id", default=os.environ.get("CORRELATION_ID", "sagemaker-train")
    )
    parser.add_argument("--region", default=os.environ.get("AWS_REGION"))
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--dry-run", action="store_true", help="Print the request JSON and exit")
    args = parser.parse_args(argv)

    settings = SageMakerTrainingSettings(
        role_arn=args.role_arn,
        image_uri=args.image_uri,
        dataset_bucket=args.dataset_bucket,
        models_bucket=args.models_bucket,
        job_name=args.job_name or default_job_name(args.model_version),
        dataset_prefix=args.dataset_prefix,
        dataset_version=args.dataset_version,
        models_prefix=args.models_prefix,
        model_version=args.model_version,
        calibration_key=args.calibration_key,
        instance_type=args.instance_type,
        volume_size_gb=args.volume_size_gb,
        max_runtime_seconds=args.max_runtime_seconds,
        rounds=args.rounds,
        backtest_origins=args.backtest_origins,
        backtest_step_days=args.backtest_step_days,
        correlation_id=args.correlation_id,
        region=args.region,
    )
    if args.dry_run:
        print(json.dumps(build_training_job_request(settings), indent=2))
        return 0
    summary = run_sagemaker_training(settings, poll_seconds=args.poll_seconds)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
