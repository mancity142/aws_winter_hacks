"""Nightly MLOps job on ECS Fargate (Member B, deliverable B5).

Runs LOSO evaluation, the rolling-origin forecast backtest and a full model
retrain. Publishes model files to S3 (or a local directory in local mode) and
model metrics to DynamoDB under ``EVAL#<model_version>`` /
``METRIC#<date>#<name>`` keys using conditional writes so a retried task does
not duplicate items.

Usage:
    python -m jobs.nightly --mode local --dataset-dir ml/data/dataset_version=v1.0.0 \
        --output-dir ml/artifacts/local/nightly
    python -m jobs.nightly --mode aws   # uses env vars set by the ECS task definition
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from airwindow_ml.backfill import load_dataset
from airwindow_ml.config import (
    ESTIMATE_MODEL_VERSION,
    FORECAST_MODEL_VERSION,
    ML_ROOT,
    CityConfig,
)
from airwindow_ml.contexts import conditional_put
from airwindow_ml.estimates import compute_ground_estimates
from airwindow_ml.features import training_frame
from airwindow_ml.forecast import (
    ForecasterParams,
    forecast_metrics_summary,
    rolling_origin_backtest,
    train_final_model,
)
from airwindow_ml.loso import run_loso_calibration
from airwindow_ml.qc import annotate_readings
from airwindow_ml.spatial import Calibration


@dataclass(frozen=True)
class NightlySettings:
    dataset_version: str = "v1.0.0"
    model_version: str = FORECAST_MODEL_VERSION
    estimate_model_version: str = ESTIMATE_MODEL_VERSION
    correlation_id: str = "nightly"
    run_date: str | None = None
    dataset_bucket: str | None = None
    dataset_prefix: str = "raw/datasets"
    models_bucket: str | None = None
    models_prefix: str = "models"
    table_name: str | None = None
    region: str | None = None
    loso_step_hours: int = 1
    backtest_origins: int = 4
    backtest_step_days: int = 3
    rounds: int = 120


def _read_manifest(dataset_dir: str | Path) -> dict[str, Any]:
    """Return the dataset manifest when present, else an empty dict."""
    path = Path(dataset_dir) / "manifest.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def dataset_version_from_dir(dataset_dir: str | Path) -> str | None:
    """Read the dataset version from manifest.json, then from the folder name."""
    manifest = _read_manifest(dataset_dir)
    version = manifest.get("dataset_version")
    if version:
        return str(version)
    name = Path(dataset_dir).name
    if name.startswith("dataset_version="):
        return name.split("=", 1)[1] or None
    return None


def resolve_dataset_version(
    mode: str, cli_version: str | None, dataset_dir: str | Path, env_version: str
) -> str:
    """Pick the dataset version: CLI flag, then local manifest or folder name, then env."""
    if cli_version:
        return cli_version
    if mode == "local":
        found = dataset_version_from_dir(dataset_dir)
        if found:
            return found
    return env_version


def collect_eval_metrics(
    calibration_payload: dict[str, Any],
    backtest_report: dict[str, Any],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Flatten calibration, backtest and training results into named metrics."""
    metrics = calibration_payload["metrics"]
    holdout = metrics["holdout"]
    bands = metrics["holdout_trust_bands"]
    ablation = calibration_payload["ablation"]
    overall = backtest_report["overall"]
    forecast = forecast_metrics_summary(backtest_report)
    rows: list[tuple[str, Any, str]] = [
        ("loso_mae", holdout.get("mae"), "ug/m3"),
        ("loso_mae_nearest_baseline", holdout.get("mae_nearest_baseline"), "ug/m3"),
        ("loso_mae_skill_vs_nearest_pct", holdout.get("skill_vs_nearest_pct"), "percent"),
        ("loso_coverage80_holdout", holdout.get("coverage80"), "ratio"),
        ("loso_coverage80_in_sample", metrics["in_sample"].get("coverage80"), "ratio"),
        ("loso_mean_interval_width", holdout.get("mean_interval_width"), "ug/m3"),
        ("calibration_q80", calibration_payload["calibration"].get("q80"), "multiplier"),
        ("trust_high_mae", bands["high"].get("mae"), "ug/m3"),
        ("trust_medium_mae", bands["medium"].get("mae"), "ug/m3"),
        ("trust_low_mae", bands["low"].get("mae"), "ug/m3"),
        ("ablation_time_alignment_mae_delta_pct", ablation.get("delta_mae_holdout_pct"),
         "percent"),
        ("forecast_mae", forecast.get("forecast_mae"), "ug/m3"),
        ("forecast_pinball", forecast.get("forecast_pinball"), "pinball"),
        ("forecast_coverage80", forecast.get("forecast_coverage80"), "ratio"),
        ("forecast_persistence_mae", forecast.get("forecast_persistence_mae"), "ug/m3"),
        ("forecast_climatology_mae", forecast.get("forecast_climatology_mae"), "ug/m3"),
        ("forecast_cams_mae", forecast.get("forecast_cams_mae"), "ug/m3"),
        ("forecast_mae_skill_vs_persistence_pct",
         forecast.get("forecast_mae_skill_vs_persistence_pct"), "percent"),
        ("forecast_mae_skill_vs_climatology_pct",
         forecast.get("forecast_mae_skill_vs_climatology_pct"), "percent"),
        ("forecast_mae_skill_vs_cams_pct", forecast.get("forecast_mae_skill_vs_cams_pct"),
         "percent"),
        ("forecast_pinball_skill_vs_persistence_pct",
         overall["skill"].get("pinball_vs_persistence_pct"), "percent"),
        ("forecast_pinball_skill_vs_cams_pct",
         overall["skill"].get("pinball_vs_cams_pct"), "percent"),
        ("forecast_training_rows", metadata.get("training_rows"), "rows"),
        ("forecast_backtest_predictions", backtest_report.get("n_predictions"), "rows"),
    ]
    collected: list[dict[str, Any]] = []
    for name, value, unit in rows:
        if value is None:
            continue
        collected.append({"name": name, "value": round(float(value), 4), "unit": unit})
    return collected


def build_eval_items(
    metrics: list[dict[str, Any]],
    model_version: str,
    run_date: str,
    correlation_id: str,
    dataset_version: str,
    estimate_model_version: str = ESTIMATE_MODEL_VERSION,
) -> list[dict[str, Any]]:
    """Build DynamoDB PutItem payloads for EVAL# metrics."""
    items: list[dict[str, Any]] = []
    for metric in metrics:
        items.append(
            {
                "PK": {"S": f"EVAL#{model_version}"},
                "SK": {"S": f"METRIC#{run_date}#{metric['name']}"},
                "model_version": {"S": model_version},
                "estimate_model_version": {"S": estimate_model_version},
                "date": {"S": run_date},
                "name": {"S": metric["name"]},
                "value": {"N": repr(float(metric["value"]))},
                "unit": {"S": metric["unit"]},
                "dataset_version": {"S": dataset_version},
                "correlation_id": {"S": correlation_id},
            }
        )
    return items


def simplify_eval_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Plain-JSON view of eval items for local artifacts and the offline eval route."""
    return [
        {
            "PK": item["PK"]["S"],
            "SK": item["SK"]["S"],
            "model_version": item["model_version"]["S"],
            "date": item["date"]["S"],
            "name": item["name"]["S"],
            "value": float(item["value"]["N"]),
            "unit": item["unit"]["S"],
            "dataset_version": item["dataset_version"]["S"],
            "correlation_id": item["correlation_id"]["S"],
        }
        for item in items
    ]


def write_eval_metrics(
    dynamo_client: Any, table_name: str, items: list[dict[str, Any]]
) -> dict[str, int]:
    """Write eval metrics idempotently. Existing items are counted as skipped."""
    written = 0
    skipped = 0
    for item in items:
        if conditional_put(dynamo_client, table_name, item):
            written += 1
        else:
            skipped += 1
    return {"written": written, "skipped": skipped, "total": len(items)}


def run_evaluation(
    city: CityConfig,
    frames: dict[str, pd.DataFrame],
    settings: NightlySettings,
    model_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate, backtest and retrain the models. Pure function of its inputs."""
    annotated = annotate_readings(frames["readings"])
    calibration_payload, aligned, _unaligned = run_loso_calibration(
        city,
        annotated,
        dataset_version=settings.dataset_version,
        step_hours=settings.loso_step_hours,
    )
    calibration = Calibration.from_dict(calibration_payload["calibration"])
    estimates = compute_ground_estimates(city, annotated, calibration=calibration)
    frame = training_frame(estimates, frames["weather"], frames["cams"], city)
    params = ForecasterParams(num_boost_round=settings.rounds)
    backtest = rolling_origin_backtest(
        frame,
        model_version=settings.model_version,
        dataset_version=settings.dataset_version,
        n_origins=settings.backtest_origins,
        step_days=settings.backtest_step_days,
        params=params,
    )
    _model, metadata = train_final_model(
        frame,
        model_dir,
        model_version=settings.model_version,
        dataset_version=settings.dataset_version,
        params=params,
    )
    metrics = collect_eval_metrics(calibration_payload, backtest, metadata)
    return {
        "calibration": calibration_payload,
        "backtest": backtest,
        "model_metadata": metadata,
        "metrics": metrics,
        "estimates_rows": int(len(estimates)),
        "loso_samples": int(len(aligned)),
    }


def _run_date(settings: NightlySettings) -> str:
    return settings.run_date or datetime.now(UTC).date().isoformat()


def _write_local_artifacts(
    output_dir: Path,
    result: dict[str, Any],
    settings: NightlySettings,
    run_date: str,
    items: list[dict[str, Any]],
    dataset_source: str | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "loso_calibration.json").write_text(
        json.dumps(result["calibration"], indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "forecast_backtest.json").write_text(
        json.dumps(result["backtest"], indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "run_date": run_date,
        "model_version": settings.model_version,
        "estimate_model_version": settings.estimate_model_version,
        "dataset_version": settings.dataset_version,
        "dataset_source": dataset_source,
        "correlation_id": settings.correlation_id,
        "metrics": {
            metric["name"]: {"value": metric["value"], "unit": metric["unit"]}
            for metric in result["metrics"]
        },
        "eval_items": simplify_eval_items(items),
        "model_metadata": result["model_metadata"],
    }
    (output_dir / "nightly_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def run_local_nightly(
    city: CityConfig,
    dataset_dir: str | Path,
    output_dir: str | Path,
    settings: NightlySettings,
    metrics_out: str | Path | None = None,
) -> dict[str, Any]:
    """Offline nightly run from a local versioned dataset directory."""
    manifest = _read_manifest(dataset_dir)
    frames = load_dataset(dataset_dir)
    out = Path(output_dir)
    model_dir = out / "models" / settings.model_version
    result = run_evaluation(city, frames, settings, model_dir)
    run_date = _run_date(settings)
    items = build_eval_items(
        result["metrics"],
        settings.model_version,
        run_date,
        settings.correlation_id,
        settings.dataset_version,
        settings.estimate_model_version,
    )
    _write_local_artifacts(
        out, result, settings, run_date, items, dataset_source=manifest.get("source")
    )
    if metrics_out is not None:
        destination = Path(metrics_out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            (out / "nightly_metrics.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    return {
        "mode": "local",
        "run_date": run_date,
        "model_version": settings.model_version,
        "dataset_version": settings.dataset_version,
        "correlation_id": settings.correlation_id,
        "metrics_count": len(result["metrics"]),
        "metrics": {metric["name"]: metric["value"] for metric in result["metrics"]},
        "output_dir": str(out),
        "model_dir": str(model_dir),
    }


def download_dataset_from_s3(
    s3_client: Any, bucket: str, prefix: str, version: str, dest_dir: str | Path
) -> Path:
    """Download a versioned dataset directory from S3 into dest_dir."""
    target = Path(dest_dir)
    target.mkdir(parents=True, exist_ok=True)
    key_prefix = "/".join(
        part for part in (prefix.strip("/"), f"dataset_version={version}") if part
    ) + "/"
    keys: list[str] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": key_prefix}
        if token:
            kwargs["ContinuationToken"] = token
        listing = s3_client.list_objects_v2(**kwargs)
        keys.extend(
            item["Key"] for item in listing.get("Contents", []) if not item["Key"].endswith("/")
        )
        if not listing.get("IsTruncated"):
            break
        token = listing.get("NextContinuationToken")
        if not token:
            break
    if not keys:
        raise FileNotFoundError(f"no dataset objects under s3://{bucket}/{key_prefix}")
    for key in keys:
        response = s3_client.get_object(Bucket=bucket, Key=key)
        filename = key.rsplit("/", 1)[-1]
        (target / filename).write_bytes(response["Body"].read())
    if not (target / "manifest.json").exists():
        raise FileNotFoundError(f"dataset manifest missing under s3://{bucket}/{key_prefix}")
    return target


def upload_models_to_s3(
    s3_client: Any,
    model_dir: str | Path,
    bucket: str,
    model_version: str,
    prefix: str = "models",
) -> list[str]:
    """Upload model files (txt absence JSON metadata) under models/<version>/."""
    source = Path(model_dir)
    files = sorted(path for path in source.iterdir() if path.is_file())
    if not files:
        raise FileNotFoundError(f"no model files to upload in {source}")
    uploaded: list[str] = []
    for path in files:
        key = "/".join(part for part in (prefix.strip("/"), model_version, path.name) if part)
        content_type = (
            "application/octet-stream" if path.suffix == ".txt" else "application/json"
        )
        s3_client.put_object(
            Bucket=bucket, Key=key, Body=path.read_bytes(), ContentType=content_type
        )
        uploaded.append(f"s3://{bucket}/{key}")
    return uploaded


def run_aws_nightly(
    settings: NightlySettings,
    s3_client: Any = None,
    dynamo_client: Any = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Nightly run in ECS Fargate: S3 dataset in, S3 models and DynamoDB metrics out."""
    if not settings.dataset_bucket or not settings.models_bucket or not settings.table_name:
        raise ValueError("dataset_bucket, models_bucket and table_name are required in aws mode")
    if s3_client is None or dynamo_client is None:
        import boto3  # lazy import so local mode needs no AWS SDK

        s3_client = s3_client or boto3.client("s3", region_name=settings.region)
        dynamo_client = dynamo_client or boto3.client("dynamodb", region_name=settings.region)
    work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="airwindow-nightly-"))
    work.mkdir(parents=True, exist_ok=True)
    dataset_dir = download_dataset_from_s3(
        s3_client,
        settings.dataset_bucket,
        settings.dataset_prefix,
        settings.dataset_version,
        work / "dataset",
    )
    manifest = _read_manifest(dataset_dir)
    city = CityConfig.load(os.environ.get("CITY_CONFIG"))
    model_dir = work / "models" / settings.model_version
    result = run_evaluation(city, load_dataset(dataset_dir), settings, model_dir)
    run_date = _run_date(settings)
    uploaded = upload_models_to_s3(
        s3_client, model_dir, settings.models_bucket, settings.model_version, settings.models_prefix
    )
    items = build_eval_items(
        result["metrics"],
        settings.model_version,
        run_date,
        settings.correlation_id,
        settings.dataset_version,
        settings.estimate_model_version,
    )
    write_result = write_eval_metrics(dynamo_client, settings.table_name, items)
    report = {
        "run_date": run_date,
        "model_version": settings.model_version,
        "estimate_model_version": settings.estimate_model_version,
        "dataset_version": settings.dataset_version,
        "dataset_source": manifest.get("source"),
        "correlation_id": settings.correlation_id,
        "metrics": {
            metric["name"]: {"value": metric["value"], "unit": metric["unit"]}
            for metric in result["metrics"]
        },
        "loso_calibration": result["calibration"]["calibration"],
        "backtest_overall": result["backtest"]["overall"],
    }
    report_key = f"{settings.models_prefix.strip('/')}/{settings.model_version}/nightly_report.json"
    s3_client.put_object(
        Bucket=settings.models_bucket,
        Key=report_key,
        Body=(json.dumps(report, indent=2) + "\n").encode("utf-8"),
        ContentType="application/json",
    )
    uploaded.append(f"s3://{settings.models_bucket}/{report_key}")
    return {
        "mode": "aws",
        "run_date": run_date,
        "model_version": settings.model_version,
        "correlation_id": settings.correlation_id,
        "dataset_dir": str(dataset_dir),
        "uploaded": uploaded,
        "dynamodb": write_result,
        "metrics_count": len(result["metrics"]),
    }


def settings_from_env() -> NightlySettings:
    version = os.environ.get("DATASET_VERSION", "v1.0.0")
    return NightlySettings(
        dataset_version=version,
        model_version=os.environ.get("MODEL_VERSION", FORECAST_MODEL_VERSION),
        correlation_id=os.environ.get("CORRELATION_ID", f"nightly-{version}"),
        run_date=os.environ.get("RUN_DATE") or None,
        dataset_bucket=os.environ.get("DATASET_BUCKET"),
        dataset_prefix=os.environ.get("DATASET_PREFIX", "raw/datasets"),
        models_bucket=os.environ.get("MODELS_BUCKET"),
        models_prefix=os.environ.get("MODELS_PREFIX", "models"),
        table_name=os.environ.get("DYNAMO_TABLE", "AirWindow"),
        region=os.environ.get("AWS_REGION"),
        backtest_origins=int(os.environ.get("BACKTEST_ORIGINS", "4")),
        backtest_step_days=int(os.environ.get("BACKTEST_STEP_DAYS", "3")),
        rounds=int(os.environ.get("FORECAST_ROUNDS", "120")),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clear Air Window nightly MLOps job.")
    parser.add_argument("--mode", choices=["local", "aws"],
                        default=os.environ.get("NIGHTLY_MODE", "local"))
    parser.add_argument("--city-config", default=None)
    parser.add_argument("--dataset-dir",
                        default=str(ML_ROOT / "data" / "dataset_version=v1.0.0"))
    parser.add_argument("--dataset-version", default=os.environ.get("DATASET_VERSION"))
    parser.add_argument("--output-dir",
                        default=str(ML_ROOT / "artifacts" / "local" / "nightly"))
    parser.add_argument("--metrics-out", default=None,
                        help="Optional extra path for the nightly_metrics.json summary")
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--run-date", default=None)
    parser.add_argument("--correlation-id", default=None)
    parser.add_argument("--origins", type=int, default=None)
    parser.add_argument("--step-days", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    city = CityConfig.load(args.city_config)
    base = settings_from_env()
    dataset_version = resolve_dataset_version(
        args.mode, args.dataset_version, args.dataset_dir, base.dataset_version
    )
    correlation_id = (
        args.correlation_id
        or os.environ.get("CORRELATION_ID")
        or f"nightly-{dataset_version}"
    )
    settings = NightlySettings(
        **{
            **asdict(base),
            "dataset_version": dataset_version,
            "model_version": args.model_version or base.model_version,
            "correlation_id": correlation_id,
            "run_date": args.run_date or base.run_date,
            "backtest_origins": args.origins or base.backtest_origins,
            "backtest_step_days": args.step_days or base.backtest_step_days,
            "rounds": args.rounds or base.rounds,
        }
    )
    if args.mode == "local":
        summary = run_local_nightly(
            city, args.dataset_dir, args.output_dir, settings, metrics_out=args.metrics_out
        )
    else:
        summary = run_aws_nightly(settings)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
