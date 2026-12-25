"""Run LOSO calibration and ablation on a versioned dataset and write report artifacts.

Usage:
    python ml/scripts/run_loso.py --dataset-dir ml/data/dataset_version=v1.0.0 \
        --out-dir docs/reports
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airwindow_ml.backfill import load_dataset  # noqa: E402
from airwindow_ml.config import ML_ROOT, REPO_ROOT, CityConfig  # noqa: E402
from airwindow_ml.loso import run_loso_calibration  # noqa: E402
from airwindow_ml.plotting import calibration_plot  # noqa: E402
from airwindow_ml.qc import annotate_readings  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city-config", default=None)
    parser.add_argument("--dataset-dir", default=str(ML_ROOT / "data" / "dataset_version=v1.0.0"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "docs" / "reports"))
    parser.add_argument("--step-hours", type=int, default=1)
    args = parser.parse_args(argv)

    city = CityConfig.load(args.city_config)
    dataset_dir = Path(args.dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    frames = load_dataset(dataset_dir)
    annotated = annotate_readings(frames["readings"])
    payload, aligned, unaligned = run_loso_calibration(
        city,
        annotated,
        dataset_version=manifest["dataset_version"],
        step_hours=args.step_hours,
    )
    payload["dataset_source"] = manifest.get("source")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "loso_calibration.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    from airwindow_ml.spatial import Calibration

    plot_path = calibration_plot(
        aligned, unaligned, Calibration.from_dict(payload["calibration"]),
        out_dir / "calibration_plot.png",
    )
    print(json.dumps(payload["metrics"]["holdout"], indent=2))
    print(json.dumps(payload["ablation"], indent=2))
    print(f"wrote {json_path} and {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
