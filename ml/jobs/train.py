"""Train the quantile forecaster inside a SageMaker training job or locally.

SageMaker injects ``SM_CHANNEL_TRAIN``, ``SM_CHANNEL_CALIBRATION`` (optional),
``SM_MODEL_DIR`` and ``SM_OUTPUT_DATA_DIR``. The model files written to
``SM_MODEL_DIR`` become ``model.tar.gz`` in the job output; the metrics file
written to ``SM_OUTPUT_DATA_DIR`` becomes the job output data.

Usage:
    python -m jobs.train --dataset-dir ml/data/dataset_version=v1.0.0 \\
        --model-dir ml/artifacts/local/sagemaker/model \\
        --metrics-dir ml/artifacts/local/sagemaker/metrics
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from airwindow_ml.backfill import load_dataset
from airwindow_ml.config import FORECAST_MODEL_VERSION, ML_ROOT, CityConfig
from airwindow_ml.estimates import compute_ground_estimates
from airwindow_ml.features import training_frame
from airwindow_ml.forecast import (
    ForecasterParams,
    forecast_metrics_summary,
    rolling_origin_backtest,
    train_final_model,
)
from airwindow_ml.loso import load_calibration_file
from airwindow_ml.qc import annotate_readings
from airwindow_ml.spatial import Calibration

# Custom SageMaker containers get no SM_CHANNEL_* / SM_*_DIR env vars, so the
# launcher mounts the channels and outputs at these fixed paths.
SAGEMAKER_INPUT_DIR = Path("/opt/ml/input/data")
SAGEMAKER_MODEL_DIR = Path("/opt/ml/model")
SAGEMAKER_OUTPUT_DIR = Path("/opt/ml/output/data")


def _calibration_from_dir(directory: str | Path | None) -> tuple[Calibration, str | None]:
    if not directory:
        return Calibration(), None
    base = Path(directory)
    if base.is_file():
        return load_calibration_file(str(base)), str(base)
    candidates = sorted(base.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"no calibration JSON found in {base}")
    return load_calibration_file(str(candidates[0])), str(candidates[0])


def train_and_save(
    city: CityConfig,
    dataset_dir: str | Path,
    model_dir: str | Path,
    metrics_dir: str | Path | None = None,
    *,
    model_version: str = FORECAST_MODEL_VERSION,
    rounds: int = 150,
    dataset_version: str | None = None,
    calibration_file: str | Path | None = None,
    backtest_origins: int = 0,
    backtest_step_days: int = 2,
    correlation_id: str = "sagemaker-train",
) -> dict[str, Any]:
    """Fit the final quantile model, save it and optionally run a backtest summary."""
    source = Path(dataset_dir)
    manifest_path = source / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    resolved_version = dataset_version or manifest.get("dataset_version") or "unknown"
    frames = load_dataset(source)
    annotated = annotate_readings(frames["readings"])
    calibration, used_calibration = _calibration_from_dir(calibration_file)
    estimates = compute_ground_estimates(city, annotated, calibration=calibration)
    frame = training_frame(estimates, frames["weather"], frames["cams"], city)
    params = ForecasterParams(num_boost_round=rounds)

    backtest_overall: dict[str, Any] | None = None
    metrics: dict[str, Any] = {}
    if backtest_origins > 0:
        report = rolling_origin_backtest(
            frame,
            model_version=model_version,
            dataset_version=resolved_version,
            n_origins=backtest_origins,
            step_days=backtest_step_days,
            params=params,
        )
        backtest_overall = report["overall"]
        metrics.update(forecast_metrics_summary({"overall": backtest_overall}))

    _, metadata = train_final_model(
        frame,
        model_dir,
        model_version=model_version,
        dataset_version=resolved_version,
        params=params,
    )
    metrics["forecast_training_rows"] = int(metadata["training_rows"])
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "model_version": model_version,
        "dataset_version": resolved_version,
        "correlation_id": correlation_id,
        "calibration_file": Path(used_calibration).name if used_calibration else None,
        "metrics": metrics,
        "training": metadata,
        "backtest_overall": backtest_overall,
    }
    if metrics_dir is not None:
        target = Path(metrics_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "training_metrics.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def _calibration_arg(value: str | None) -> str | None:
    if value:
        return value
    channel = os.environ.get("SM_CHANNEL_CALIBRATION")
    if not channel and (SAGEMAKER_INPUT_DIR / "calibration").is_dir():
        channel = str(SAGEMAKER_INPUT_DIR / "calibration")
    if not channel:
        return None
    directory = Path(channel)
    if directory.is_file():
        return str(directory)
    candidates = sorted(directory.glob("*.json"))
    return str(candidates[0]) if candidates else None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Clear Air Window quantile forecaster.")
    parser.add_argument("--city-config", default=None)
    parser.add_argument(
        "--dataset-dir",
        default=os.environ.get("SM_CHANNEL_TRAIN")
        or (
            str(SAGEMAKER_INPUT_DIR / "train")
            if (SAGEMAKER_INPUT_DIR / "train").is_dir()
            else str(ML_ROOT / "data" / "dataset_version=v1.0.0")
        ),
    )
    parser.add_argument("--dataset-version", default=None)
    parser.add_argument("--calibration-file", default=None)
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("SM_MODEL_DIR")
        or (
            str(SAGEMAKER_MODEL_DIR)
            if SAGEMAKER_MODEL_DIR.is_dir()
            else str(ML_ROOT / "models" / FORECAST_MODEL_VERSION)
        ),
    )
    parser.add_argument(
        "--metrics-dir",
        default=os.environ.get("SM_OUTPUT_DATA_DIR")
        or (str(SAGEMAKER_OUTPUT_DIR) if SAGEMAKER_OUTPUT_DIR.is_dir() else None),
    )
    parser.add_argument("--model-version", default=FORECAST_MODEL_VERSION)
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--backtest-origins", type=int, default=0)
    parser.add_argument("--backtest-step-days", type=int, default=2)
    parser.add_argument(
        "--correlation-id", default=os.environ.get("CORRELATION_ID", "sagemaker-train")
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    city = CityConfig.load(args.city_config)
    calibration_file = _calibration_arg(args.calibration_file)
    payload = train_and_save(
        city,
        args.dataset_dir,
        args.model_dir,
        args.metrics_dir,
        model_version=args.model_version,
        rounds=args.rounds,
        dataset_version=args.dataset_version,
        calibration_file=calibration_file,
        backtest_origins=args.backtest_origins,
        backtest_step_days=args.backtest_step_days,
        correlation_id=args.correlation_id,
    )
    summary = {
        "model_version": payload["model_version"],
        "dataset_version": payload["dataset_version"],
        "correlation_id": payload["correlation_id"],
        "model_dir": args.model_dir,
        "metrics": payload["metrics"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
