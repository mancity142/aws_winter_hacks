"""Tests for B1: pilot-city config, synthetic generator and versioned backfill."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from airwindow_ml.backfill import load_dataset, run_backfill, verify_manifest
from airwindow_ml.config import CityConfig
from airwindow_ml.synthetic import generate_synthetic_dataset, spatial_factor


def test_pilot_city_config_loads():
    city = CityConfig.load()
    assert city.city_id == "delhi"
    assert city.cpcb_pm25_limit == 60.0
    assert len(city.stations) == 10
    assert len(city.grounds) == 6
    assert city.station("DL-ITO").lat == pytest.approx(28.6289)
    assert city.ground("g1").session_min == 120
    with pytest.raises(KeyError):
        city.station("missing")


def test_pilot_city_config_pins_live_openaq_locations():
    city = CityConfig.load()
    assert city.station("DL-RK-PURAM").openaq_location_id == 17
    assert city.station("DL-DWARKA").openaq_location_id == 6931
    assert city.station("DL-PUNJABI-BAGH").openaq_location_id == 50
    assert city.station("GUR-GURUGRAM").openaq_location_id == 10825
    assert city.station("DL-ANAND-VIHAR").openaq_location_id is None


def test_spatial_factor_is_smooth_and_centred():
    assert spatial_factor(28.61, 77.21) == pytest.approx(
        1.0
        + 0.11 * 0.0
        - 0.09 * 0.0
        + 0.09 * math.sin(1.6 * 0.01)
        + 0.07 * math.cos(1.9 * 0.01)
    )
    assert 0.85 < spatial_factor(28.4595, 77.0266) < 1.25
    assert 0.85 < spatial_factor(28.7325, 77.111) < 1.25
    # the field has a real urban gradient: stations must not all read the same value
    values = {round(spatial_factor(lat, lon), 3) for lat, lon in
              [(28.6289, 77.2405), (28.4595, 77.0266), (28.7325, 77.111), (28.535, 77.28)]}
    assert len(values) == 4


def test_synthetic_dataset_is_deterministic(city):
    first = generate_synthetic_dataset(city, "2026-11-20", "2026-11-22", seed=11)
    second = generate_synthetic_dataset(city, "2026-11-20", "2026-11-22", seed=11)
    other = generate_synthetic_dataset(city, "2026-11-20", "2026-11-22", seed=12)
    pd.testing.assert_frame_equal(first.readings, second.readings)
    pd.testing.assert_frame_equal(first.weather, second.weather)
    assert not first.readings["pm25"].equals(other.readings["pm25"])


def test_synthetic_dataset_shape_and_realism(city):
    dataset = generate_synthetic_dataset(city, "2026-10-01", "2026-11-03", seed=3)
    readings = dataset.readings
    assert set(readings.columns) == {"station_id", "ts", "pm25", "source", "quality"}
    assert set(readings["station_id"]) == {s.station_id for s in city.stations}
    assert str(readings["ts"].dt.tz) == "UTC"
    median = readings["pm25"].median()
    assert 60 < median < 400
    # injected faults exist in the raw stream for QC to catch
    assert (readings["pm25"] < 0).any()
    assert (readings["pm25"] > 1000).any()
    assert len(dataset.weather) == len(readings["ts"].drop_duplicates())
    assert set(dataset.cams["ground_id"]) == {g.ground_id for g in city.grounds}
    assert len(dataset.ground_truth) == 6 * len(dataset.weather)


def test_synthetic_injects_stuck_sensor(city):
    dataset = generate_synthetic_dataset(city, "2026-10-01", "2026-10-20", seed=3)
    rohini = dataset.readings[dataset.readings["station_id"] == "DL-ROHINI"]
    start = pd.Timestamp("2026-10-01", tz="UTC")
    window = rohini[(rohini["ts"] >= start + pd.Timedelta(hours=300))
                    & (rohini["ts"] <= start + pd.Timedelta(hours=335))]
    stuck_run = window["pm25"].to_numpy()
    assert len(stuck_run) == 36
    assert len(set(stuck_run)) == 1


def test_backfill_writes_manifest_and_is_reproducible(city, tmp_path):
    start, end = "2026-11-20", "2026-11-22"
    first = run_backfill(city, start, end, version="v-test", source="synthetic",
                         out_dir=tmp_path / "a")
    second = run_backfill(city, start, end, version="v-test", source="synthetic",
                          out_dir=tmp_path / "b")

    manifest = first.manifest
    assert manifest["dataset_version"] == "v-test"
    assert manifest["city_id"] == "delhi"
    assert manifest["source"] == "synthetic"
    assert manifest["start"] == start and manifest["end"] == end
    assert set(manifest["files"]) == {"readings", "weather", "cams", "ground_truth"}
    assert manifest["dataset_sha256"] == second.manifest["dataset_sha256"]
    assert manifest["total_rows"] > 0
    assert (first.output_dir / "manifest.json").exists()
    on_disk = json.loads((first.output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest

    ok, problems = verify_manifest(first.output_dir)
    assert ok, problems
    frames = load_dataset(second.output_dir)
    assert set(frames) == {"readings", "weather", "cams", "ground_truth"}
    assert str(frames["readings"]["ts"].dt.tz) == "UTC"


def test_verify_manifest_detects_tampering(city, tmp_path):
    result = run_backfill(city, "2026-11-20", "2026-11-21", version="v-tamper",
                          source="synthetic", out_dir=tmp_path)
    ok, problems = verify_manifest(result.output_dir)
    assert ok, problems
    target = result.output_dir / "readings.csv.gz"
    target.write_bytes(target.read_bytes() + b"tamper")
    ok, problems = verify_manifest(result.output_dir)
    assert not ok
    assert any("readings.csv.gz" in p for p in problems)


def test_backfill_rejects_bad_arguments(city, tmp_path):
    with pytest.raises(ValueError):
        run_backfill(city, "2026-11-22", "2026-11-20", version="v1", out_dir=tmp_path)
    with pytest.raises(ValueError):
        run_backfill(city, "2026-11-20", "2026-11-22", version="v1", source="magic",
                     out_dir=tmp_path)


def test_live_backfill_requires_api_key(city, tmp_path):
    from airwindow_ml.sources import SourceError

    with pytest.raises(SourceError):
        run_backfill(city, "2026-11-20", "2026-11-22", version="v-live", source="live",
                     out_dir=tmp_path, openaq_key="")


def test_upload_dataset_uses_injected_client(city, tmp_path):
    from airwindow_ml.backfill import upload_dataset

    result = run_backfill(city, "2026-11-20", "2026-11-20", version="v-s3",
                          source="synthetic", out_dir=tmp_path)

    class FakeS3:
        def __init__(self):
            self.calls = []

        def upload_file(self, filename, bucket, key):
            self.calls.append((Path(filename).name, bucket, key))

    fake = FakeS3()
    uploaded = upload_dataset(result.output_dir, "s3://raw-bucket/raw/datasets", s3_client=fake)
    assert any(u.startswith("s3://raw-bucket/raw/datasets/dataset_version=v-s3/") for u in uploaded)
    names = {name for name, _, _ in fake.calls}
    assert {"manifest.json", "readings.csv.gz"} <= names
    with pytest.raises(ValueError):
        upload_dataset(result.output_dir, "http://bad", s3_client=fake)
