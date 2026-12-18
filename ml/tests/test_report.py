"""Tests for the written evaluation report generator (B6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from airwindow_ml.report import build_eval_report

REPORTS_DIR = Path(__file__).resolve().parents[2] / "docs" / "reports"


def test_build_eval_report_from_committed_artifacts():
    report = build_eval_report(REPORTS_DIR)
    assert report.startswith("# Clear Air Window — Evaluation Report (Member B)")
    assert "Scope note" in report and "synthetic" in report.lower()
    assert "## 1. Resume metrics / scorecard" in report
    assert "## 2. LOSO calibration and trust bands" in report
    assert "## 3. Time-alignment ablation" in report
    assert "## 4. Quantile forecast skill" in report
    assert "## 5. Spatial method benchmark" in report
    assert "## 6. Nightly MLOps scorecard" in report
    assert "## 7. Reproducibility" in report
    assert "reports/calibration_plot.png" in report
    assert "Ordinary Kriging" in report and "Gaussian Process" in report
    assert "EVAL#fc-0.3.0" in report


def test_report_numbers_match_artifacts():
    nightly = json.loads((REPORTS_DIR / "nightly_metrics.json").read_text(encoding="utf-8"))
    loso = json.loads((REPORTS_DIR / "loso_calibration.json").read_text(encoding="utf-8"))
    backtest = json.loads((REPORTS_DIR / "forecast_backtest.json").read_text(encoding="utf-8"))
    bench = json.loads((REPORTS_DIR / "spatial_benchmark.json").read_text(encoding="utf-8"))
    report = build_eval_report(REPORTS_DIR)

    assert f"{nightly['metrics']['forecast_mae']['value']:.3f}" in report
    assert f"{nightly['metrics']['loso_mae']['value']:.2f}" in report
    assert f"{loso['calibration']['q80']:.4f}" in report
    assert f"{loso['metrics']['holdout']['mae']:.2f}" in report
    assert f"{backtest['overall']['model']['mae']:.2f}" in report
    assert f"{bench['methods']['ordinary_kriging']['mae']:.2f}" in report
    assert f"{bench['methods']['idw_time_aligned']['mae']:.2f}" in report
    assert nightly["run_date"] in report
    assert nightly["correlation_id"] in report


def test_report_raises_on_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_eval_report(tmp_path)


def test_report_script_writes_file(tmp_path):
    from scripts.build_report import main

    out = tmp_path / "eval_report.md"
    exit_code = main(["--reports-dir", str(REPORTS_DIR), "--out", str(out)])
    assert exit_code == 0
    assert out.exists()
    assert out.read_text(encoding="utf-8").startswith("# Clear Air Window")
