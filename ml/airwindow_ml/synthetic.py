"""Deterministic synthetic Delhi NCR dataset for offline development and tests.

The generator builds one shared latent PM2.5 field with a seasonal rise, a strong
local diurnal cycle, synoptic AR(1) noise and two winter smog episodes. Stations
observe a station-specific spatial factor of that field with noise, reporting gaps
and injected faults (stuck sensor, spikes, out-of-range values). Ground truth uses
the same field at ground coordinates so leave-one-station-out evaluation is honest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CityConfig
from .timeutil import to_utc


@dataclass(frozen=True)
class SyntheticDataset:
    readings: pd.DataFrame
    weather: pd.DataFrame
    cams: pd.DataFrame
    ground_truth: pd.DataFrame

    def frames(self) -> dict[str, pd.DataFrame]:
        return {
            "readings": self.readings,
            "weather": self.weather,
            "cams": self.cams,
            "ground_truth": self.ground_truth,
        }


def spatial_factor(lat: float, lon: float) -> float:
    """Smooth spatial multiplier around the Delhi centroid."""
    return float(
        1.0
        + 0.020 * (lat - 28.61)
        - 0.014 * (lon - 77.21)
        + 0.05 * np.sin(0.9 * (lat - 28.6))
        + 0.04 * np.cos(1.1 * (lon - 77.2))
    )


def _bump(hours: np.ndarray, centre: float, width: float) -> np.ndarray:
    delta = np.abs(hours - centre)
    delta = np.minimum(delta, 24.0 - delta)
    return np.exp(-0.5 * (delta / width) ** 2)


def _latent_field(ts: pd.DatetimeIndex, utc_offset: float, rng: np.random.Generator) -> np.ndarray:
    n = len(ts)
    days = np.arange(n, dtype=float) / 24.0
    ist_hours = (ts.hour.to_numpy(dtype=float) + utc_offset) % 24.0

    seasonal = 95.0 + 0.85 * days
    amplitude = 45.0 + 0.35 * days
    shape = (
        0.65 * _bump(ist_hours, 8.5, 2.2)
        + 0.80 * _bump(ist_hours, 21.0, 3.0)
        + 0.25 * _bump(ist_hours, 0.5, 2.0)
        - 0.42
    )
    ar = np.zeros(n, dtype=float)
    for i in range(1, n):
        ar[i] = 0.93 * ar[i - 1] + rng.normal(0.0, 11.0)

    episode = np.ones(n, dtype=float)
    day_offsets = (ts.tz_convert("UTC") - ts[0]).total_seconds().to_numpy() / 86400.0
    start_day = pd.Timestamp("2026-11-06", tz="UTC")
    if ts[0] <= start_day <= ts[-1]:
        d0 = (start_day - ts[0]).total_seconds() / 86400.0
        episode[(day_offsets >= d0) & (day_offsets <= d0 + 7.0)] = 1.32
    start_day2 = pd.Timestamp("2026-12-01", tz="UTC")
    if ts[0] <= start_day2 <= ts[-1]:
        d0 = (start_day2 - ts[0]).total_seconds() / 86400.0
        episode[(day_offsets >= d0) & (day_offsets <= d0 + 6.0)] = 1.40

    return np.maximum(20.0, seasonal * episode + amplitude * shape + ar)


def _missing_mask(n: int, rng: np.random.Generator) -> np.ndarray:
    missing = rng.random(n) < 0.035
    idx = 0
    while idx < n:
        if rng.random() < 0.03:
            length = int(rng.integers(2, 9))
            missing[idx : idx + length] = True
            idx += length
        else:
            idx += 1
    return missing


def generate_synthetic_dataset(
    city: CityConfig,
    start: str,
    end: str,
    seed: int | None = None,
) -> SyntheticDataset:
    """Generate the deterministic pilot-city dataset between start and end (inclusive)."""
    actual_seed = city.seed if seed is None else int(seed)
    rng = np.random.default_rng(actual_seed)
    ts = pd.date_range(to_utc(start).floor("h"), to_utc(end).floor("h"), freq="h", tz="UTC")
    n = len(ts)
    latent = _latent_field(ts, city.utc_offset_hours, rng)
    days = np.arange(n, dtype=float) / 24.0
    ist_hours = (ts.hour.to_numpy(dtype=float) + city.utc_offset_hours) % 24.0

    reading_frames: list[pd.DataFrame] = []
    for station in city.stations:
        factor = spatial_factor(station.lat, station.lon) * (1.0 + rng.normal(0.0, 0.025))
        bias = rng.normal(0.0, 6.0)
        noise = rng.normal(0.0, 6.0 + 0.04 * latent)
        values = np.maximum(3.0, latent * factor + bias + noise)
        missing = _missing_mask(n, rng)

        if station.station_id == "DL-ROHINI" and n > 336:
            values[300:336] = values[299]
            missing[300:336] = False
        if station.station_id == "DL-ITO" and n > 500:
            values[500] *= 3.5
        if station.station_id == "DL-DWARKA" and n > 900:
            values[900] *= 3.5
        if station.station_id == "DL-OKHLA" and n > 1400:
            values[1400] *= 3.5
        if station.station_id == "DL-ANAND-VIHAR" and n > 700:
            values[700] = 1800.0
            missing[700] = False
        if station.station_id == "DL-SIRIFORT" and n > 701:
            values[701] = -12.0
            missing[701] = False

        keep = ~missing
        reading_frames.append(
            pd.DataFrame(
                {
                    "station_id": station.station_id,
                    "ts": ts[keep],
                    "pm25": np.round(values[keep], 2),
                    "source": "openaq",
                    "quality": 1.0,
                }
            )
        )
    readings = (
        pd.concat(reading_frames, ignore_index=True)
        .sort_values(["ts", "station_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    temperature = (
        25.0 - 0.16 * days
        + 6.5 * np.cos(2.0 * np.pi * (ist_hours - 15.0) / 24.0)
        + rng.normal(0.0, 0.8, n)
    )
    humidity = np.clip(
        62.0
        + 14.0 * np.cos(2.0 * np.pi * (ist_hours - 6.0) / 24.0)
        + 0.15 * (15.0 - temperature)
        + rng.normal(0.0, 4.0, n),
        25.0,
        98.0,
    )
    wind = np.clip(
        8.0 + 4.0 * np.cos(2.0 * np.pi * (ist_hours - 14.0) / 24.0) + rng.normal(0.0, 2.5, n),
        0.5,
        35.0,
    )
    rain_mask = rng.random(n) < 0.015
    precipitation = np.where(rain_mask, rng.gamma(1.5, 1.0, n), 0.0)
    wind_direction = (210.0 + rng.normal(0.0, 35.0, n)) % 360.0
    weather = pd.DataFrame(
        {
            "ts": ts,
            "temperature_c": np.round(temperature, 2),
            "rh_pct": np.round(humidity, 2),
            "wind_speed_kmh": np.round(wind, 2),
            "wind_dir_deg": np.round(wind_direction, 1),
            "precipitation_mm": np.round(precipitation, 2),
        }
    )

    cams_frames: list[pd.DataFrame] = []
    truth_frames: list[pd.DataFrame] = []
    for ground in city.grounds:
        factor = spatial_factor(ground.lat, ground.lon)
        field = latent * factor
        truth = np.maximum(3.0, field + rng.normal(0.0, 4.0, n))
        noise_series = pd.Series(rng.normal(0.0, 14.0, n))
        smooth_noise = noise_series.rolling(3, center=True, min_periods=1).mean().to_numpy()
        cams = np.maximum(0.0, 0.78 * field + 20.0 + smooth_noise)
        truth_frames.append(
            pd.DataFrame(
                {
                    "ts": ts,
                    "ground_id": ground.ground_id,
                    "pm25": np.round(truth, 2),
                }
            )
        )
        cams_frames.append(
            pd.DataFrame(
                {
                    "ts": ts,
                    "ground_id": ground.ground_id,
                    "cams_pm25": np.round(cams, 2),
                }
            )
        )
    cams_df = pd.concat(cams_frames, ignore_index=True)
    truth_df = pd.concat(truth_frames, ignore_index=True)

    return SyntheticDataset(readings=readings, weather=weather, cams=cams_df, ground_truth=truth_df)
