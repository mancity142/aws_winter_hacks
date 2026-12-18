"""API clients for OpenAQ v3 and Open-Meteo (weather plus CAMS air quality).

The clients use only urllib from the standard library and accept an injectable
JSON fetcher so parsing and pagination can be unit-tested without network access.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import date
from typing import Any

import pandas as pd

from .timeutil import iso_z, to_utc


class SourceError(RuntimeError):
    """Raised when an upstream data source fails or returns an unexpected payload."""


def http_get_json(
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """GET a JSON document with simple retries for rate limits, timeouts and server errors."""
    query = f"?{urllib.parse.urlencode(params)}" if params else ""
    request = urllib.request.Request(
        url + query,
        headers={
            "Accept": "application/json",
            "User-Agent": "clear-air-window-ml/0.1",
            **(headers or {}),
        },
    )
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise SourceError(f"GET {url} failed with HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        if attempt < retries - 1:
            sleep_fn(2.0 * (attempt + 1))
    raise SourceError(f"GET {url} failed after {retries} attempts: {last_error}")


JsonFetcher = Callable[..., dict[str, Any]]


class OpenAQClient:
    """Minimal OpenAQ v3 client for PM2.5 location discovery and sensor history."""

    BASE_URL = "https://api.openaq.org/v3"

    def __init__(self, api_key: str, get_json: JsonFetcher = http_get_json) -> None:
        if not api_key:
            raise SourceError("OpenAQ API key is required")
        self._headers = {"X-API-Key": api_key}
        self._get_json = get_json

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = self._get_json(f"{self.BASE_URL}{path}", params=params, headers=self._headers)
        if not isinstance(payload, dict):
            raise SourceError(f"OpenAQ returned a non-object payload for {path}")
        return payload

    @staticmethod
    def _parse_location(result: dict[str, Any]) -> dict[str, Any]:
        coords = result.get("coordinates") or {}
        sensors = []
        for sensor in result.get("sensors") or []:
            parameter = sensor.get("parameter") or {}
            name = parameter.get("name")
            if name == "pm25":
                sensors.append(
                    {
                        "sensor_id": sensor.get("id"),
                        "parameter": name,
                        "units": parameter.get("units"),
                    }
                )
        return {
            "location_id": result.get("id"),
            "location_name": result.get("name"),
            "lat": coords.get("latitude"),
            "lon": coords.get("longitude"),
            "sensors": sensors,
        }

    def get_location(self, location_id: int) -> dict[str, Any]:
        payload = self._get(f"/locations/{location_id}", {})
        results = payload.get("results")
        if not isinstance(results, list) or not results:
            raise SourceError(f"OpenAQ location {location_id} not found")
        return self._parse_location(results[0])

    def find_pm25_locations(
        self, lat: float, lon: float, radius_m: int = 25000, limit: int = 100
    ) -> list[dict[str, Any]]:
        payload = self._get(
            "/locations",
            {"coordinates": f"{lat},{lon}", "radius": radius_m, "limit": limit, "page": 1},
        )
        results = payload.get("results")
        if not isinstance(results, list):
            raise SourceError("OpenAQ /locations response has no results list")
        locations = [self._parse_location(item) for item in results]
        return [loc for loc in locations if loc["sensors"] and loc["lat"] is not None]

    def fetch_sensor_measurements(
        self,
        sensor_id: int,
        start: str | date,
        end: str | date,
        page_limit: int = 1000,
        max_pages: int = 200,
    ) -> pd.DataFrame:
        """Fetch all hourly PM2.5 measurements for one sensor."""
        rows: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            payload = self._get(
                f"/sensors/{sensor_id}/measurements",
                {
                    "datetime_from": iso_z(start),
                    "datetime_to": iso_z(end),
                    "limit": page_limit,
                    "page": page,
                },
            )
            results = payload.get("results")
            if not isinstance(results, list):
                raise SourceError(f"OpenAQ measurements for sensor {sensor_id} has no results list")
            for item in results:
                value = item.get("value")
                period = item.get("period") or {}
                stamp = (period.get("datetimeFrom") or {}).get("utc") or (
                    period.get("datetimeTo") or {}
                ).get("utc")
                if value is None or stamp is None:
                    continue
                rows.append({"ts": to_utc(stamp), "pm25": float(value)})
            if len(results) < page_limit:
                break
        frame = pd.DataFrame(rows, columns=["ts", "pm25"])
        if not frame.empty:
            frame = frame.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
        return frame


class OpenMeteoClient:
    """Open-Meteo archive (weather) and air-quality (CAMS PM2.5) client."""

    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
    AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

    def __init__(self, get_json: JsonFetcher = http_get_json) -> None:
        self._get_json = get_json

    @staticmethod
    def _check(payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict) or payload.get("error"):
            reason = payload.get("reason") if isinstance(payload, dict) else "invalid payload"
            raise SourceError(f"Open-Meteo error: {reason}")
        if not isinstance(payload.get("hourly"), dict):
            raise SourceError("Open-Meteo response has no hourly block")
        return payload

    def fetch_weather(
        self, lat: float, lon: float, start_date: str | date, end_date: str | date
    ) -> pd.DataFrame:
        payload = self._check(
            self._get_json(
                self.ARCHIVE_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": str(start_date),
                    "end_date": str(end_date),
                    "hourly": (
                        "temperature_2m,relative_humidity_2m,wind_speed_10m,"
                        "wind_direction_10m,precipitation"
                    ),
                    "timezone": "UTC",
                },
            )
        )
        hourly = payload["hourly"]
        try:
            frame = pd.DataFrame(
                {
                    "ts": to_utc_list(hourly["time"]),
                    "temperature_c": hourly["temperature_2m"],
                    "rh_pct": hourly["relative_humidity_2m"],
                    "wind_speed_kmh": hourly["wind_speed_10m"],
                    "wind_dir_deg": hourly["wind_direction_10m"],
                    "precipitation_mm": hourly["precipitation"],
                }
            )
        except KeyError as exc:
            raise SourceError(f"Open-Meteo weather response missing field {exc}") from exc
        return frame

    def fetch_air_quality_history(
        self, lat: float, lon: float, start_date: str | date, end_date: str | date
    ) -> pd.DataFrame:
        payload = self._check(
            self._get_json(
                self.AIR_QUALITY_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": str(start_date),
                    "end_date": str(end_date),
                    "hourly": "pm2_5",
                    "timezone": "UTC",
                },
            )
        )
        hourly = payload["hourly"]
        try:
            frame = pd.DataFrame({"ts": to_utc_list(hourly["time"]), "cams_pm25": hourly["pm2_5"]})
        except KeyError as exc:
            raise SourceError(f"Open-Meteo air-quality response missing field {exc}") from exc
        return frame


def to_utc_list(values: list[str]) -> pd.DatetimeIndex:
    """Parse a list of Open-Meteo UTC timestamps into a UTC DatetimeIndex."""
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(values), utc=True))
