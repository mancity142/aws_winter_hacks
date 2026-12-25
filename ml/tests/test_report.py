"""Tests for the written evaluation report generator (B6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from airwindow_ml.report import build_eval_report

REPORTS_DIR = Path(__file__).resolve().parents[2] / "docs" / "reports"


def test_build_eval_report_from_committed_artifacts():
    loso = json.loads((REPORTS_DIR / "loso_calibration.json").read_text(encoding="utf-8"))
    report = build_eval_report(REPORTS_DIR)
    assert report.startswith("# Clear Air Window — Evaluation Report (Member B)")
    assert "Scope note" in report
    assert loso["dataset_version"] in report
    source = loso.get("dataset_source")
    if source:
        assert source.lower() in report.lower()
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


ARTIFACT_NAMES = (
    "loso_calibration.json",
    "forecast_backtest.json",
    "spatial_benchmark.json",
    "nightly_metrics.json",
)


def _copy_artifacts(tmp_path, version=None, source=None, drop_version=False, drop_source=False):
    for name in ARTIFACT_NAMES:
        payload = json.loads((REPORTS_DIR / name).read_text(encoding="utf-8"))
        if version is not None:
            payload["dataset_version"] = version
        if source is not None:
            payload["dataset_source"] = source
        if drop_version:
            payload.pop("dataset_version", None)
        if drop_source:
            payload.pop("dataset_source", None)
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")


def test_report_scope_note_follows_artifact_source(tmp_path):
    _copy_artifacts(tmp_path, version="v9.9.9", source="live")
    report = build_eval_report(tmp_path)
    assert "live Delhi NCR pilot dataset `v9.9.9`" in report
    assert "Measured (live pilot, v9.9.9)" in report
    assert "from dataset `v9.9.9`" in report
    assert "--source live" in report
    assert "synthetic" not in report.lower()
    assert "Consistency warning" not in report


def test_report_scope_note_for_synthetic_artifacts(tmp_path):
    _copy_artifacts(tmp_path, version="v-syn", source="synthetic")
    report = build_eval_report(tmp_path)
    assert "deterministic offline synthetic Delhi NCR pilot dataset" in report
    assert "Measured (synthetic pilot, v-syn)" in report
    assert "--source synthetic" in report
    assert "Consistency warning" not in report


def test_report_handles_missing_source_and_version(tmp_path):
    _copy_artifacts(tmp_path, drop_version=True, drop_source=True)
    report = build_eval_report(tmp_path)
    assert "dataset source is not recorded in the report artifacts" in report
    assert "Measured (pilot, unknown)" in report
    assert "Consistency warning" not in report


def test_report_warns_when_artifacts_use_different_datasets(tmp_path):
    _copy_artifacts(tmp_path, version="v9.9.9", source="live")
    nightly_path = tmp_path / "nightly_metrics.json"
    nightly = json.loads(nightly_path.read_text(encoding="utf-8"))
    nightly["dataset_version"] = "v8.8.8"
    nightly["dataset_source"] = "synthetic"
    nightly_path.write_text(json.dumps(nightly), encoding="utf-8")
    report = build_eval_report(tmp_path)
    assert "Consistency warning" in report
    assert "`v8.8.8`" in report and "`v9.9.9`" in report
    assert "`live`" in report and "`synthetic`" in report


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
