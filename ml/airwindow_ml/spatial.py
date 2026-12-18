"""Time-aligned inverse-distance weighting (IDW) spatial estimator (B2).

For a ground and an ``as_of`` time:
    1. Take the latest usable reading per station within ``max_age_min``.
    2. If the reading is older than ``stale_after_min``, align it to ``as_of``
       using the city-wide trend: ratio of the city index at ``as_of`` to the
       city index at the reading time (median of other stations' latest values).
    3. Weight each aligned value by quality / (distance^power + eps).
    4. Return weighted mean, calibrated 80% interval (p10, p90), trust band,
       data age and station contributors.

Older data or more distant stations widen the raw interval. The LOSO
calibration factor ``q80`` rescales the raw half-width so 80% of held-out
errors fall inside the interval.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import ESTIMATE_MODEL_VERSION, ESTIMATE_SCHEMA_VERSION, CityConfig
from .timeutil import iso_z, to_utc

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class SpatialParams:
    idw_power: float = 2.0
    eps_km2: float = 0.25
    max_age_min: int = 240
    stale_after_min: int = 30
    index_lookback_min: int = 120
    sigma_age: float = 20.0
    sigma_dist: float = 22.0
    floor_sigma: float = 4.0
    z80: float = 1.2815515655446004
    align: bool = True
    min_contributors: int = 1


@dataclass(frozen=True)
class Calibration:
    """Calibrated half-width multiplier and trust-band thresholds (width units)."""

    q80: float = 1.0
    trust_high_width: float = 60.0
    trust_medium_width: float = 130.0
    model_version: str = ESTIMATE_MODEL_VERSION
    dataset_version: str | None = None
    source: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "q80": self.q80,
            "trust_high_width": self.trust_high_width,
            "trust_medium_width": self.trust_medium_width,
            "model_version": self.model_version,
            "dataset_version": self.dataset_version,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Calibration:
        return cls(
            q80=float(raw.get("q80", 1.0)),
            trust_high_width=float(raw.get("trust_high_width", 60.0)),
            trust_medium_width=float(raw.get("trust_medium_width", 130.0)),
            model_version=str(raw.get("model_version", ESTIMATE_MODEL_VERSION)),
            dataset_version=raw.get("dataset_version"),
            source=str(raw.get("source", "file")),
        )


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> Any:
    """Great-circle distance in kilometres."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(np.asarray(lat2) - np.asarray(lat1))
    dlambda = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    value = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    if np.ndim(value) == 0:
        return float(value)
    return value


@dataclass
class StationSeries:
    """Usable readings of one station sorted by time, for fast latest-at lookups."""

    station_id: str
    lat: float
    lon: float
    ts: list[pd.Timestamp] = field(default_factory=list)
    pm25: list[float] = field(default_factory=list)
    quality: list[float] = field(default_factory=list)

    def latest_at(
        self, target: pd.Timestamp, max_age_min: float
    ) -> tuple[pd.Timestamp, float, float, int] | None:
        """Latest reading at or before target within max_age_min."""
        position = bisect.bisect_right(self.ts, target) - 1
        if position < 0:
            return None
        age_min = (target - self.ts[position]).total_seconds() / 60.0
        if age_min < 0 or age_min > max_age_min:
            return None
        return (
            self.ts[position],
            self.pm25[position],
            self.quality[position],
            int(round(age_min)),
        )

    def at_exact(
        self, target: pd.Timestamp, tolerance_min: float = 1.0
    ) -> tuple[float, float] | None:
        """Value at exactly the target time (used for LOSO truth)."""
        position = bisect.bisect_left(self.ts, target)
        if position >= len(self.ts):
            return None
        delta = abs((self.ts[position] - target).total_seconds()) / 60.0
        if delta > tolerance_min:
            return None
        return self.pm25[position], self.quality[position]

    @classmethod
    def from_frame(
        cls, station_id: str, lat: float, lon: float, frame: pd.DataFrame
    ) -> StationSeries:
        ordered = frame.sort_values("ts", kind="mergesort")
        quality = (
            ordered["quality"].astype(float).tolist()
            if "quality" in ordered.columns
            else [1.0] * len(ordered)
        )
        return cls(
            station_id=station_id,
            lat=float(lat),
            lon=float(lon),
            ts=[to_utc(t) for t in ordered["ts"]],
            pm25=ordered["pm25"].astype(float).tolist(),
            quality=quality,
        )


def build_station_series(
    readings: pd.DataFrame,
    city: CityConfig,
    usable_only: bool = True,
) -> dict[str, StationSeries]:
    """Convert a readings frame into StationSeries keyed by station_id."""
    frame = readings
    if usable_only and "usable" in frame.columns:
        frame = frame[frame["usable"].astype(bool)]
    series: dict[str, StationSeries] = {}
    for station in city.stations:
        subset = frame[frame["station_id"] == station.station_id]
        if subset.empty:
            continue
        series[station.station_id] = StationSeries.from_frame(
            station.station_id, station.lat, station.lon, subset
        )
    return series


def city_index_at(
    series_map: dict[str, StationSeries],
    target: pd.Timestamp,
    lookback_min: float = 120.0,
    exclude: str | Iterable[str] | None = None,
) -> float | None:
    """City-wide PM2.5 index at a time: median of stations' latest values."""
    excluded = {exclude} if isinstance(exclude, str) else set(exclude or ())
    values: list[float] = []
    for station_id, series in series_map.items():
        if station_id in excluded:
            continue
        latest = series.latest_at(target, lookback_min)
        if latest is not None:
            values.append(latest[1])
    if not values:
        return None
    return float(np.median(values))


def align_reading(
    value: float,
    obs_ts: pd.Timestamp,
    target_ts: pd.Timestamp,
    series_map: dict[str, StationSeries],
    station_id: str,
    params: SpatialParams,
) -> tuple[float, float]:
    """Align a stale reading to target_ts with the city-wide trend ratio."""
    age_min = (target_ts - obs_ts).total_seconds() / 60.0
    if not params.align or age_min <= params.stale_after_min:
        return value, 1.0
    city_obs = city_index_at(
        series_map, obs_ts, params.index_lookback_min, exclude=station_id
    )
    city_target = city_index_at(
        series_map, target_ts, params.index_lookback_min, exclude=station_id
    )
    if city_obs is None or city_target is None or city_obs <= 0.0:
        return value, 1.0
    factor = float(np.clip(city_target / city_obs, 0.5, 2.0))
    return value * factor, factor


@dataclass(frozen=True)
class Contributor:
    station_id: str
    distance_km: float
    age_min: int
    weight: float
    aligned: bool = False


@dataclass(frozen=True)
class Estimate:
    ground_id: str
    as_of: pd.Timestamp
    pm25_mean: float
    p10: float
    p90: float
    data_age_min: int
    trust: str
    contributors: tuple[Contributor, ...]
    raw_half_width: float
    half_width: float
    model_version: str = ESTIMATE_MODEL_VERSION
    alignment_applied: bool = False

    @property
    def width(self) -> float:
        return self.p90 - self.p10

    def to_contract(self, correlation_id: str) -> dict[str, Any]:
        """Return the Estimate contract payload (schema_version 1.0)."""
        mean = round(max(0.0, self.pm25_mean), 2)
        p10 = round(max(0.0, min(self.p10, mean)), 2)
        p90 = round(max(self.p90, mean), 2)
        contributors = sorted(self.contributors, key=lambda c: c.weight, reverse=True)
        payload: dict[str, Any] = {
            "schema_version": ESTIMATE_SCHEMA_VERSION,
            "ground_id": self.ground_id,
            "as_of": iso_z(self.as_of),
            "pm25_mean": mean,
            "p10": p10,
            "p90": p90,
            "data_age_min": int(self.data_age_min),
            "trust": self.trust,
            "contributors": [
                {
                    "station_id": c.station_id,
                    "distance_km": round(float(c.distance_km), 2),
                    "age_min": int(c.age_min),
                    "weight": round(float(c.weight), 4),
                }
                for c in contributors
            ],
            "model_version": self.model_version,
            "correlation_id": correlation_id,
        }
        return payload


def trust_band(width: float, calibration: Calibration) -> str:
    if width <= calibration.trust_high_width:
        return "high"
    if width <= calibration.trust_medium_width:
        return "medium"
    return "low"


def estimate_ground(
    ground_id: str,
    lat: float,
    lon: float,
    as_of: pd.Timestamp | str,
    series_map: dict[str, StationSeries],
    params: SpatialParams = SpatialParams(),
    calibration: Calibration = Calibration(),
    align: bool | None = None,
) -> Estimate | None:
    """Estimate ground-level PM2.5 at (lat, lon) for time as_of."""
    target = to_utc(as_of)
    effective_align = params.align if align is None else bool(align)
    effective_params = params if effective_align == params.align else SpatialParams(
        **{**params.__dict__, "align": effective_align}
    )

    observations: list[dict[str, Any]] = []
    for station_id in sorted(series_map):
        series = series_map[station_id]
        latest = series.latest_at(target, effective_params.max_age_min)
        if latest is None:
            continue
        obs_ts, value, quality, age_min = latest
        if quality <= 0.0 or not math.isfinite(value):
            continue
        distance = float(haversine_km(lat, lon, series.lat, series.lon))
        aligned_value, factor = align_reading(
            value, obs_ts, target, series_map, station_id, effective_params
        )
        observations.append(
            {
                "station_id": station_id,
                "distance_km": distance,
                "age_min": age_min,
                "quality": float(quality),
                "aligned_value": aligned_value,
                "aligned": factor != 1.0,
            }
        )
    if len(observations) < effective_params.min_contributors:
        return None

    raw_weights = np.array(
        [
            obs["quality"]
            / (obs["distance_km"] ** effective_params.idw_power + effective_params.eps_km2)
            for obs in observations
        ],
        dtype=float,
    )
    weights = raw_weights / raw_weights.sum()
    values = np.array([obs["aligned_value"] for obs in observations], dtype=float)
    mean = float(np.sum(weights * values))

    between_var = float(np.sum(weights * (values - mean) ** 2))
    if len(observations) > 1:
        n_eff = 1.0 / float(np.sum(weights**2))
        if n_eff > 1.0:
            between_var *= n_eff / (n_eff - 1.0)

    ages_hours = np.array([obs["age_min"] for obs in observations], dtype=float) / 60.0
    distances = np.array([obs["distance_km"] for obs in observations], dtype=float)
    age_eff = float(np.sum(weights * ages_hours))
    dist_eff = float(np.sum(weights * distances))
    raw_sigma = math.sqrt(
        max(0.0, between_var)
        + (effective_params.sigma_age * age_eff) ** 2
        + (effective_params.sigma_dist * dist_eff) ** 2
        + effective_params.floor_sigma**2
    )
    raw_half = effective_params.z80 * raw_sigma
    half = calibration.q80 * raw_half
    p10 = max(0.0, mean - half)
    p90 = mean + half
    width = p90 - p10
    contributors = tuple(
        Contributor(
            station_id=obs["station_id"],
            distance_km=obs["distance_km"],
            age_min=obs["age_min"],
            weight=float(weight),
            aligned=bool(obs["aligned"]),
        )
        for obs, weight in zip(observations, weights, strict=True)
    )
    return Estimate(
        ground_id=ground_id,
        as_of=target,
        pm25_mean=mean,
        p10=p10,
        p90=p90,
        data_age_min=int(min(obs["age_min"] for obs in observations)),
        trust=trust_band(width, calibration),
        contributors=contributors,
        raw_half_width=raw_half,
        half_width=half,
        model_version=calibration.model_version,
        alignment_applied=any(obs["aligned"] for obs in observations),
    )
