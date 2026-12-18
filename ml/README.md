# Member B — data, QC, spatial estimation and ML

This directory holds Member B's pipeline for Clear Air Window: versioned backfill,
QC rules, time-aligned inverse-distance weighting (IDW), LOSO calibration and
trust bands, LightGBM quantile forecasting, nightly MLOps on ECS Fargate, and the
`/v1/grounds/{id}/estimate` and `/v1/eval` routes.

## Layout

| Path | Purpose |
| --- | --- |
| `airwindow_ml/` | Python package: QC, spatial estimator, LOSO, forecaster, kriging, contexts, report |
| `lambdas/qc_and_estimate/` | Scheduled QC + estimate job and `GET /v1/grounds/{id}/estimate` |
| `lambdas/forecast/` | Hourly forecast Lambda loading models from S3 |
| `lambdas/eval/` | `GET /v1/eval` scorecard route |
| `jobs/nightly.py` | Nightly evaluation, retraining and EVAL# metric publishing |
| `configs/pilot_city.json` | Delhi NCR stations, grounds and thresholds |
| `scripts/` | CLI entry points (backfill, LOSO, backtest, benchmark, report, ECR push) |
| `infra/nightly-stack.yaml` | ECR, ECS Fargate task, EventBridge schedule and DLQ |
| `Dockerfile` | Nightly job image (python:3.12-slim, non-root) |
| `tests/` | Unit, contract and handler tests |
| `data/` | Local generated datasets (not committed) |
| `models/` | Local trained models (not committed) |

## Environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ml pytest ruff
```

## Commands

```bash
# B1: build the versioned dataset (offline synthetic by default)
.venv/Scripts/python.exe -m airwindow_ml.backfill --source synthetic --version v1.0.0

# Live backfill (OpenAQ key required; Open-Meteo needs no key)
OPENAQ_API_KEY=... .venv/Scripts/python.exe -m airwindow_ml.backfill \
  --source live --start 2026-10-01 --end 2026-12-18 --version v1.0.1 \
  --s3-uri s3://<raw-bucket>/raw/datasets

# B3: LOSO calibration, trust bands, ablation and calibration plot
.venv/Scripts/python.exe ml/scripts/run_loso.py   --dataset-dir ml/data/dataset_version=v1.0.0 --out-dir docs/reports

# B4: rolling-origin backtest and final model (ml/models/fc-0.3.0)
.venv/Scripts/python.exe ml/scripts/run_backtest.py   --dataset-dir ml/data/dataset_version=v1.0.0 --out-dir docs/reports   --model-dir ml/models/fc-0.3.0

# B5: nightly evaluation, retraining and EVAL# metrics (local mode)
.venv/Scripts/python.exe -m jobs.nightly --mode local   --dataset-dir ml/data/dataset_version=v1.0.0 --output-dir ml/artifacts/local/nightly   --metrics-out docs/reports/nightly_metrics.json --run-date 2026-12-18   --correlation-id nightly-v1.0.0

# B6: Kriging/GP benchmark and written evaluation report
.venv/Scripts/python.exe ml/scripts/run_benchmark.py   --dataset-dir ml/data/dataset_version=v1.0.0 --out docs/reports/spatial_benchmark.json
.venv/Scripts/python.exe ml/scripts/build_report.py   --reports-dir docs/reports --out docs/eval_report.md

# Checks
.venv/Scripts/python.exe -m ruff check ml
.venv/Scripts/python.exe -m pytest ml/tests -q
```

## Lambdas and routes

| Handler | Trigger | Behaviour |
| --- | --- | --- |
| `lambdas.qc_and_estimate.handler` | EventBridge schedule and `GET /v1/grounds/{id}/estimate` | Runs QC and time-aligned IDW for every ground, validates the Estimate contract, writes `GROUND#<id>/EST#<as_of>` and `EST#LATEST` with conditional writes. API mode returns the contract or 404/503 with a correlation id. |
| `lambdas.forecast.handler` | Hourly EventBridge schedule | Loads the quantile model from S3, predicts p10/p50/p90 for the next 24 h per ground, validates the Forecast contract and writes `FCST#<issued>#<target>` with conditional writes. |
| `lambdas.eval.handler` | `GET /v1/eval` | Groups DynamoDB `EVAL#<version>/METRIC#<date>#<name>` items into a scorecard. |

Each handler has an offline mode driven by environment variables: `LOCAL_DATASET_DIR`,
`LOCAL_MODEL_DIR`, `LOCAL_NOW`, `LOCAL_CALIBRATION_FILE`, `LOCAL_FORECAST_OUT`,
`LOCAL_ESTIMATE_OUT` and `EVAL_LOCAL_FILE`. AWS mode uses `DYNAMO_TABLE=AirWindow`, 
`MODELS_BUCKET`, `DATASET_BUCKET`, `CALIBRATION_KEY`, `MODEL_PREFIX` and `AWS_REGION`.

## Nightly job on Fargate

Environment: `NIGHTLY_MODE=aws`, `DATASET_BUCKET`, `DATASET_PREFIX=raw/datasets`,
`DATASET_VERSION`, `MODELS_BUCKET`, `MODELS_PREFIX=models`, `DYNAMO_TABLE=AirWindow`,
`AWS_REGION`, optional `BACKTEST_ORIGINS`, `BACKTEST_STEP_DAYS`, `FORECAST_ROUNDS`.

Build and push the image with `AWS_REGION=ap-south-1 ml/scripts/build_and_push.sh v1`.
Deploy `ml/infra/nightly-stack.yaml` with the resulting image URI.

## Evaluation report

The written report is [docs/eval_report.md](../docs/eval_report.md). It is generated
from `docs/reports/loso_calibration.json`, `forecast_backtest.json`,
`spatial_benchmark.json`, `nightly_metrics.json` and `calibration_plot.png`. All
committed metrics come from the offline synthetic pilot and are labelled as such.

## Stretch: managed SageMaker AI training job

The stretch item runs quantile-forecaster training as a managed SageMaker AI
training job. It uses the same image as the nightly job with the custom
entrypoint `python -m jobs.train`, reads the versioned dataset channel from S3,
and writes `model.tar.gz` plus metrics to the SageMaker output prefix. The
launcher then promotes the model files to `models/<model_version>/` so the
forecast Lambda loads the managed-training model without any change.

```bash
# 1. Deploy the execution role stack (needs the raw and models buckets)
aws cloudformation deploy --template-file ml/infra/sagemaker-stack.yaml \
  --stack-name airwindow-b-sagemaker-dev \
  --parameter-overrides Environment=dev DatasetBucket=<raw-bucket> ModelsBucket=<models-bucket> \
  --capabilities CAPABILITY_IAM

# 2. Print the create_training_job request without AWS calls
.venv/Scripts/python.exe ml/scripts/run_sagemaker_training.py --dry-run

# 3. Submit, wait and promote the model artifacts
SAGEMAKER_ROLE_ARN=... NIGHTLY_IMAGE_URI=... DATASET_BUCKET=... MODELS_BUCKET=... \
  .venv/Scripts/python.exe ml/scripts/run_sagemaker_training.py --dataset-version v1.0.0

# 4. Local entrypoint (same code path as the job container)
.venv/Scripts/python.exe -m jobs.train --dataset-dir ml/data/dataset_version=v1.0.0 \
  --model-dir ml/artifacts/local/sagemaker/model \
  --metrics-dir ml/artifacts/local/sagemaker/metrics
```

The job request, polling, failure handling, artifact promotion and training
entrypoint are tested offline with fake SageMaker and S3 clients. The real job
was not submitted from this workspace because it has no AWS credentials.

## Data notes

- Source attribution: OpenAQ v3 (CC BY 4.0), Open-Meteo weather and CAMS air
  quality (CC BY 4.0), CPCB via data.gov.in (GODL India).
- Historical CAMS forecasts are not published as an archive. The live backfill
  uses Open-Meteo's CAMS-based `pm2_5` history as the raw CAMS baseline and the
  evaluation report says so.
- The synthetic dataset keeps every pipeline stage testable and reproducible
  without API keys. It is never used as evidence for real-world accuracy; the
  evaluation report labels which numbers come from the offline synthetic pilot.
