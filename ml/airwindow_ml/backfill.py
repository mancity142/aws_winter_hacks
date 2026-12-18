"""Versioned historical dataset backfill (Member B, deliverable B1).

Builds a reproducible dataset from the OpenAQ v3 archive and Open-Meteo history
(or from the deterministic synthetic generator for offline work), writes
gzip-compressed CSV partitions plus a manifest with SHA-256 checksums, and
optionally uploads the dataset to S3.

Usage:
    python -m airwindow_ml.backfill --source synthetic --version v1.0.0
    python -m airwindow_ml.backfill --source live --version v1.0.1 \
        --start 2026-10-01 --end 2026-12-18 --s3-uri s3://bucket/raw/datasets
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__
from .config import ML_ROOT, CityConfig
from .sources import OpenAQClient, OpenMeteoClient, SourceError
from .synthetic import generate_synthetic_dataset
from .timeutil import iso_series, to_utc

FRAME_NAMES = ("readings", "weather", "cams", "ground_truth")
TIMESTAMP_COLUMNS = ("ts",)


@dataclass(frozen=True)
class BackfillResult:
    version: str
    output_dir: Path
    manifest: dict[str, Any]
    uploaded: tuple[str, ...] = ()


def _write_csv_gz(frame: pd.DataFrame, path: Path) -> None:
    """Write a deterministic gzip CSV: fixed mtime, no stored filename, LF line endings."""
    out = frame.copy()
    for column in TIMESTAMP_COLUMNS:
        if column in out.columns:
            out[column] = iso_series(out[column])
    out = out.sort_values(["ts"] + [c for c in ("station_id", "ground_id") if c in out.columns])
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as text:
                out.to_csv(text, index=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nearest_location(client: OpenAQClient, lat: float, lon: float) -> dict[str, Any]:
    locations = client.find_pm25_locations(lat, lon)
    if not locations:
        raise SourceError(f"no OpenAQ PM2.5 location near {lat},{lon}")

    def distance(loc: dict[str, Any]) -> float:
        dlat = float(loc["lat"]) - lat
        dlon = float(loc["lon"]) - lon
        return math.hypot(dlat, dlon)

    return min(locations, key=distance)


def fetch_live_dataset(
    city: CityConfig,
    start: str,
    end: str,
    openaq_key: str,
    openaq_client: OpenAQClient | None = None,
    meteo_client: OpenMeteoClient | None = None,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Fetch real data for the pilot city. A failing station does not block the others."""
    if not openaq_key:
        raise SourceError("OPENAQ_API_KEY is required for live backfill")
    openaq = openaq_client or OpenAQClient(openaq_key)
    meteo = meteo_client or OpenMeteoClient()
    start_date = to_utc(start).date().isoformat()
    end_date = to_utc(end).date().isoformat()
    warnings: list[str] = []
    frames: list[pd.DataFrame] = []
    for station in city.stations:
        try:
            if station.openaq_location_id is not None:
                location = openaq.get_location(station.openaq_location_id)
            else:
                location = _nearest_location(openaq, station.lat, station.lon)
            sensor = location["sensors"][0]
            measurements = openaq.fetch_sensor_measurements(sensor["sensor_id"], start, end)
            if measurements.empty:
                warnings.append(f"{station.station_id}: no measurements returned")
                continue
            measurements["station_id"] = station.station_id
            measurements["source"] = "openaq"
            measurements["quality"] = 1.0
            frames.append(measurements[["station_id", "ts", "pm25", "source", "quality"]])
        except SourceError as exc:
            warnings.append(f"{station.station_id}: {exc}")
    if not frames:
        raise SourceError("all stations failed for live backfill: " + "; ".join(warnings))
    readings = pd.concat(frames, ignore_index=True)
    weather = meteo.fetch_weather(city.lat, city.lon, start_date, end_date)
    air_quality = meteo.fetch_air_quality_history(city.lat, city.lon, start_date, end_date)
    cams_frames = [
        air_quality.assign(ground_id=ground.ground_id) for ground in city.grounds
    ]
    cams = pd.concat(cams_frames, ignore_index=True)[["ts", "ground_id", "cams_pm25"]]
    return {"readings": readings, "weather": weather, "cams": cams}, warnings


def _build_manifest(
    dataset_dir: Path,
    version: str,
    city_id: str,
    source: str,
    start: str,
    end: str,
    seed: int | None,
    correlation_id: str,
) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(dataset_dir.glob("*.csv.gz")):
        name = path.name.removesuffix(".csv.gz")
        row_count = int(pd.read_csv(path, usecols=[0]).shape[0])
        files[name] = {"file": path.name, "rows": row_count, "bytes": path.stat().st_size,
                       "sha256": _sha256(path)}
    digest = hashlib.sha256(
        "\n".join(f"{name}:{info['sha256']}" for name, info in sorted(files.items())).encode()
    ).hexdigest()
    return {
        "manifest_version": "1",
        "dataset_version": version,
        "city_id": city_id,
        "source": source,
        "start": start,
        "end": end,
        "seed": seed,
        "correlation_id": correlation_id,
        "generated_by": f"airwindow-ml {__version__}",
        "files": files,
        "total_rows": sum(info["rows"] for info in files.values()),
        "dataset_sha256": digest,
    }


def upload_dataset(dataset_dir: Path, s3_uri: str, s3_client: Any = None) -> tuple[str, ...]:
    """Upload every dataset file and the manifest to s3://bucket/prefix."""
    if not s3_uri.startswith("s3://"):
        raise ValueError("s3_uri must start with s3://")
    bucket, _, prefix = s3_uri.removeprefix("s3://").partition("/")
    if not bucket:
        raise ValueError("s3_uri has no bucket")
    client = s3_client
    if client is None:
        import boto3  # imported lazily so offline mode needs no AWS SDK

        client = boto3.client("s3")
    uploaded: list[str] = []
    for path in sorted(dataset_dir.iterdir()):
        if not path.is_file():
            continue
        key = "/".join(part for part in (prefix.strip("/"), dataset_dir.name, path.name) if part)
        client.upload_file(str(path), bucket, key)
        uploaded.append(f"s3://{bucket}/{key}")
    return tuple(uploaded)


def run_backfill(
    city: CityConfig,
    start: str,
    end: str,
    version: str,
    source: str = "synthetic",
    out_dir: str | Path | None = None,
    s3_uri: str | None = None,
    openaq_key: str | None = None,
    correlation_id: str | None = None,
    synthetic_seed: int | None = None,
    openaq_client: OpenAQClient | None = None,
    meteo_client: OpenMeteoClient | None = None,
    s3_client: Any = None,
) -> BackfillResult:
    """Rebuild a versioned dataset from scratch and write its manifest."""
    if source not in ("synthetic", "live"):
        raise ValueError("source must be 'synthetic' or 'live'")
    start_iso, end_iso = to_utc(start).strftime("%Y-%m-%d"), to_utc(end).strftime("%Y-%m-%d")
    if to_utc(start_iso) > to_utc(end_iso):
        raise ValueError("start must not be after end")
    base_dir = Path(out_dir) if out_dir is not None else ML_ROOT / "data"
    dataset_dir = base_dir / f"dataset_version={version}"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    corr = correlation_id or f"backfill-{city.city_id}-{version}"
    warnings: list[str] = []
    if source == "synthetic":
        seed = city.seed if synthetic_seed is None else int(synthetic_seed)
        dataset = generate_synthetic_dataset(city, start_iso, end_iso, seed=seed)
        frames: dict[str, pd.DataFrame] = dataset.frames()
    else:
        seed = None
        frames, warnings = fetch_live_dataset(
            city, start_iso, end_iso, openaq_key or "", openaq_client=openaq_client,
            meteo_client=meteo_client,
        )

    existing = {p.name for p in dataset_dir.glob("*.csv.gz")}
    for name, frame in frames.items():
        _write_csv_gz(frame, dataset_dir / f"{name}.csv.gz")
    expected = {f"{name}.csv.gz" for name in frames}
    for stale in existing - expected:
        (dataset_dir / stale).unlink()

    manifest = _build_manifest(
        dataset_dir, version, city.city_id, source, start_iso, end_iso, seed, corr
    )
    if warnings:
        manifest["warnings"] = warnings
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    uploaded: tuple[str, ...] = ()
    if s3_uri:
        uploaded = upload_dataset(dataset_dir, s3_uri, s3_client=s3_client)
    return BackfillResult(version=version, output_dir=dataset_dir, manifest=manifest,
                          uploaded=uploaded)


def load_dataset(dataset_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load a versioned dataset directory into DataFrames with UTC timestamps."""
    path = Path(dataset_dir)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    frames: dict[str, pd.DataFrame] = {}
    for name in manifest["files"]:
        file_path = path / f"{name}.csv.gz"
        frame = pd.read_csv(file_path)
        if "ts" in frame.columns:
            frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
        frames[name] = frame
    return frames


def verify_manifest(dataset_dir: str | Path) -> tuple[bool, list[str]]:
    """Check that every file listed in manifest.json exists and matches its checksum."""
    path = Path(dataset_dir)
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        return False, ["manifest.json is missing"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for info in manifest.get("files", {}).values():
        file_path = path / info["file"]
        if not file_path.exists():
            problems.append(f"{info['file']} is missing")
            continue
        if _sha256(file_path) != info["sha256"]:
            problems.append(f"{info['file']} checksum mismatch")
            continue
        try:
            rows = int(pd.read_csv(file_path, usecols=[0]).shape[0])
        except Exception as exc:  # corrupt gzip or CSV
            problems.append(f"{info['file']} is unreadable: {exc}")
            continue
        if rows != info["rows"]:
            problems.append(f"{info['file']} row count {rows} != {info['rows']}")
    return (not problems), problems


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a versioned Clear Air Window dataset.")
    parser.add_argument("--city-config", default=None, help="Path to city config JSON")
    parser.add_argument("--source", choices=["synthetic", "live"], default="synthetic")
    parser.add_argument("--start", default="2026-10-01", help="Start date (UTC, YYYY-MM-DD)")
    parser.add_argument(
        "--end", default=datetime.now(UTC).strftime("%Y-%m-%d"), help="End date (UTC)"
    )
    parser.add_argument("--version", default=None, help="Dataset version, default city config")
    parser.add_argument("--out", default=None, help="Output directory, default ml/data")
    parser.add_argument("--s3-uri", default=None, help="Optional s3://bucket/prefix target")
    parser.add_argument("--correlation-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    city = CityConfig.load(args.city_config)
    version = args.version or city.dataset_version
    result = run_backfill(
        city,
        start=args.start,
        end=args.end,
        version=version,
        source=args.source,
        out_dir=args.out,
        s3_uri=args.s3_uri,
        openaq_key=__import__("os").environ.get("OPENAQ_API_KEY"),
        correlation_id=args.correlation_id,
        synthetic_seed=args.seed,
    )
    print(json.dumps(result.manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
