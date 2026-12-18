# Member B — data, QC, spatial estimation and ML

This directory holds Member B's pipeline for Clear Air Window: versioned backfill,
QC rules, time-aligned inverse-distance weighting (IDW), LOSO calibration and
trust bands, LightGBM quantile forecasting, nightly MLOps on ECS Fargate, and the
`/v1/grounds/{id}/estimate` and `/v1/eval` routes.

## Layout

| Path | Purpose |
| --- | --- |
| `airwindow_ml/` | Python package with the pipeline and Lambdas |
| `configs/pilot_city.json` | Delhi NCR stations, grounds and thresholds |
| `scripts/` | CLI entry points |
| `tests/` | Unit and contract tests |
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

# Checks
.venv/Scripts/python.exe -m ruff check ml
.venv/Scripts/python.exe -m pytest ml/tests -q
```

## Data notes

- Source attribution: OpenAQ v3 (CC BY 4.0), Open-Meteo weather and CAMS air
  quality (CC BY 4.0), CPCB via data.gov.in (GODL India).
- Historical CAMS forecasts are not published as an archive. The live backfill
  uses Open-Meteo's CAMS-based `pm2_5` history as the raw CAMS baseline and the
  evaluation report says so.
- The synthetic dataset keeps every pipeline stage testable and reproducible
  without API keys. It is never used as evidence for real-world accuracy; the
  evaluation report labels which numbers come from the offline synthetic pilot.
