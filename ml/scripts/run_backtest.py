"""Run the rolling-origin forecast backtest, train the final model and write the report.

Usage:
    python ml/scripts/run_backtest.py --dataset-dir ml/data/dataset_version=v1.0.0 \
        --out-dir docs/reports --model-dir ml/models/fc-0.3.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwindow_ml.backfill import load_dataset  # noqa: E402
from airwindow_ml.config import (  # noqa: E402
    FORECAST_MODEL_VERSION,
    ML_ROOT,
    REPO_ROOT,
    CityConfig,
)
from airwindow_ml.estimates import compute_ground_estimates  # noqa: E402
from airwindow_ml.features import training_frame  # noqa: E402
from airwindow_ml.forecast import (  # noqa: E402
    ForecasterParams,
    rolling_origin_backtest,
    train_final_model,
)
from airwindow_ml.loso import load_calibration_file  # noqa: E402
from airwindow_ml.qc import annotate_readings  # noqa: E402
from airwindow_ml.spatial import Calibration  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city-config", default=None)
    parser.add_argument("--dataset-dir", default=str(ML_ROOT / "data" / "dataset_version=v1.0.0"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "docs" / "reports"))
    parser.add_argument("--calibration-file", default=None)
    parser.add_argument("--model-dir", default=str(ML_ROOT / "models" / FORECAST_MODEL_VERSION))
    parser.add_argument("--origins", type=int, default=8)
    parser.add_argument("--step-days", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=150)
    args = parser.parse_args(argv)

    city = CityConfig.load(args.city_config)
    dataset_dir = Path(args.dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    frames = load_dataset(dataset_dir)
    annotated = annotate_readings(frames["readings"])

    out_dir = Path(args.out_dir)
    calibration_path = (
        Path(args.calibration_file)
        if args.calibration_file
        else out_dir / "loso_calibration.json"
    )
    calibration = (
        load_calibration_file(str(calibration_path))
        if calibration_path.exists()
        else Calibration()
    )
    estimates = compute_ground_estimates(city, annotated, calibration=calibration)
    frame = training_frame(estimates, frames["weather"], frames["cams"], city)
    params = ForecasterParams(num_boost_round=args.rounds)
    report = rolling_origin_backtest(
        frame,
        model_version=FORECAST_MODEL_VERSION,
        dataset_version=manifest["dataset_version"],
        n_origins=args.origins,
        step_days=args.step_days,
        params=params,
    )
    model_dir = Path(args.model_dir)
    _, metadata = train_final_model(
        frame,
        model_dir,
        model_version=FORECAST_MODEL_VERSION,
        dataset_version=manifest["dataset_version"],
        params=params,
    )
    try:
        model_label = str(model_dir.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        model_label = str(model_dir)
    report["training"] = {
        "rows": metadata["training_rows"],
        "target_start": metadata["target_start"],
        "target_end": metadata["target_end"],
        "model_dir": model_label,
    }
    report["estimates_rows"] = int(len(estimates))
    report["dataset_source"] = manifest.get("source")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "forecast_backtest.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"wrote {report_path} and model {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
