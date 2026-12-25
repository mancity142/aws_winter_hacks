"""Run the spatial method benchmark and write docs/reports/spatial_benchmark.json.

Usage:
    python ml/scripts/run_benchmark.py --dataset-dir ml/data/dataset_version=v1.0.0 \
        --out docs/reports/spatial_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwindow_ml.backfill import load_dataset  # noqa: E402
from airwindow_ml.benchmark import run_spatial_benchmark  # noqa: E402
from airwindow_ml.config import ML_ROOT, REPO_ROOT, CityConfig  # noqa: E402
from airwindow_ml.loso import load_calibration_file  # noqa: E402
from airwindow_ml.qc import annotate_readings  # noqa: E402
from airwindow_ml.spatial import Calibration  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city-config", default=None)
    parser.add_argument("--dataset-dir", default=str(ML_ROOT / "data" / "dataset_version=v1.0.0"))
    parser.add_argument("--calibration-file",
                        default=str(REPO_ROOT / "docs" / "reports" / "loso_calibration.json"))
    parser.add_argument("--out",
                        default=str(REPO_ROOT / "docs" / "reports" / "spatial_benchmark.json"))
    parser.add_argument("--step-hours", type=int, default=6)
    args = parser.parse_args(argv)

    city = CityConfig.load(args.city_config)
    dataset_dir = Path(args.dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    calibration_path = Path(args.calibration_file)
    calibration = (
        load_calibration_file(str(calibration_path)) if calibration_path.exists() else Calibration()
    )
    frames = load_dataset(dataset_dir)
    annotated = annotate_readings(frames["readings"])
    payload = run_spatial_benchmark(
        city,
        annotated,
        calibration=calibration,
        dataset_version=manifest["dataset_version"],
        step_hours=args.step_hours,
    )
    payload["dataset_source"] = manifest.get("source")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["methods"], indent=2))
    print(json.dumps(payload["comparison"], indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
