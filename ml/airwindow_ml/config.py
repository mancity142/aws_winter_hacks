"""Pilot-city, station and ground configuration for Clear Air Window."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
CONFIG_DIR = ML_ROOT / "configs"
DEFAULT_CITY_CONFIG = CONFIG_DIR / "pilot_city.json"

ESTIMATE_SCHEMA_VERSION = "1.0"
FORECAST_SCHEMA_VERSION = "1.0"
ESTIMATE_MODEL_VERSION = "est-0.4.0"
FORECAST_MODEL_VERSION = "fc-0.3.0"


@dataclass(frozen=True)
class Station:
    station_id: str
    name: str
    lat: float
    lon: float
    source: str = "openaq"
    openaq_location_id: int | None = None
    cpcb_station_code: str | None = None


@dataclass(frozen=True)
class Ground:
    ground_id: str
    name: str
    lat: float
    lon: float
    session_min: int = 120
    intensity: str = "moderate"


@dataclass(frozen=True)
class CityConfig:
    city_id: str
    name: str
    lat: float
    lon: float
    timezone: str
    utc_offset_hours: float
    cpcb_pm25_limit: float
    dataset_version: str
    seed: int
    stations: tuple[Station, ...]
    grounds: tuple[Ground, ...]
    attribution: dict[str, str]

    @classmethod
    def load(cls, path: str | Path | None = None) -> CityConfig:
        config_path = Path(path) if path is not None else DEFAULT_CITY_CONFIG
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        stations = tuple(Station(**item) for item in raw["stations"])
        grounds = tuple(Ground(**item) for item in raw["grounds"])
        return cls(
            city_id=raw["city_id"],
            name=raw["name"],
            lat=float(raw["lat"]),
            lon=float(raw["lon"]),
            timezone=raw["timezone"],
            utc_offset_hours=float(raw["utc_offset_hours"]),
            cpcb_pm25_limit=float(raw["cpcb_pm25_limit"]),
            dataset_version=raw["dataset_version"],
            seed=int(raw["seed"]),
            stations=stations,
            grounds=grounds,
            attribution=dict(raw.get("attribution", {})),
        )

    def station(self, station_id: str) -> Station:
        for station in self.stations:
            if station.station_id == station_id:
                return station
        raise KeyError(f"unknown station_id: {station_id}")

    def ground(self, ground_id: str) -> Ground:
        for ground in self.grounds:
            if ground.ground_id == ground_id:
                return ground
        raise KeyError(f"unknown ground_id: {ground_id}")
