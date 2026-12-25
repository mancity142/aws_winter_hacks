"""Tests for the OpenAQ v3 and Open-Meteo clients with fake fetchers."""

from __future__ import annotations

import json
import urllib.error

import pandas as pd
import pytest

import airwindow_ml.sources as sources
from airwindow_ml.sources import OpenAQClient, OpenMeteoClient, SourceError, http_get_json


def test_http_get_json_retries_timeout_and_rate_limit(monkeypatch):
    calls = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"ok": True}).encode("utf-8")

    def fake_urlopen(request, timeout=30.0):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 408, "timeout", None, None)
        if len(calls) == 2:
            raise urllib.error.HTTPError(request.full_url, 429, "rate limit", None, None)
        return FakeResponse()

    monkeypatch.setattr(sources.urllib.request, "urlopen", fake_urlopen)
    sleeps = []
    assert http_get_json("https://example.test/x", sleep_fn=sleeps.append) == {"ok": True}
    assert len(calls) == 3
    assert sleeps == [2.0, 4.0]


def test_http_get_json_does_not_retry_client_errors(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout=30.0):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 422, "bad request", None, None)

    monkeypatch.setattr(sources.urllib.request, "urlopen", fake_urlopen)
    sleeps = []
    with pytest.raises(SourceError, match="HTTP 422"):
        http_get_json("https://example.test/x", sleep_fn=sleeps.append)
    assert len(calls) == 1
    assert sleeps == []


def test_openaq_find_pm25_locations_filters_sensors():
    def fake_get(url, params=None, headers=None):
        assert headers == {"X-API-Key": "k"}
        assert params["coordinates"] == "28.62,77.24"
        return {
            "results": [
                {
                    "id": 10,
                    "name": "ITO",
                    "coordinates": {"latitude": 28.63, "longitude": 77.24},
                    "sensors": [
                        {"id": 101, "parameter": {"name": "pm25", "units": "µg/m³"}},
                        {"id": 102, "parameter": {"name": "no2", "units": "ppm"}},
                    ],
                },
                {
                    "id": 11,
                    "name": "No PM sensors",
                    "coordinates": {"latitude": 28.7, "longitude": 77.1},
                    "sensors": [{"id": 103, "parameter": {"name": "o3", "units": "ppm"}}],
                },
            ]
        }

    client = OpenAQClient("k", get_json=fake_get)
    locations = client.find_pm25_locations(28.62, 77.24)
    assert len(locations) == 1
    assert locations[0]["location_id"] == 10
    assert locations[0]["sensors"] == [
        {"sensor_id": 101, "parameter": "pm25", "units": "µg/m³"}
    ]


def test_openaq_measurements_paginate_and_deduplicate():
    pages = {
        1: {
            "results": [
                {
                    "value": 120.0,
                    "period": {"datetimeFrom": {"utc": "2026-11-20T00:00:00Z"}},
                },
                {
                    "value": 130.0,
                    "period": {"datetimeFrom": {"utc": "2026-11-20T01:00:00Z"}},
                },
            ]
        },
        2: {
            "results": [
                {
                    "value": 130.0,
                    "period": {"datetimeFrom": {"utc": "2026-11-20T01:00:00Z"}},
                },
                {
                    "value": 140.0,
                    "period": {"datetimeTo": {"utc": "2026-11-20T03:00:00Z"}},
                },
            ]
        },
        3: {"results": []},
    }

    def fake_get(url, params=None, headers=None):
        assert url.endswith("/sensors/101/measurements")
        return pages[params["page"]]

    client = OpenAQClient("k", get_json=fake_get)
    frame = client.fetch_sensor_measurements(101, "2026-11-20", "2026-11-21", page_limit=2)
    assert list(frame.columns) == ["ts", "pm25"]
    assert len(frame) == 3
    assert list(frame["pm25"]) == [120.0, 130.0, 140.0]
    assert str(frame["ts"].dt.tz) == "UTC"


def test_openaq_requires_key_and_rejects_malformed_payload():
    with pytest.raises(SourceError):
        OpenAQClient("")
    client = OpenAQClient("k", get_json=lambda *a, **k: {"unexpected": True})
    with pytest.raises(SourceError):
        client.find_pm25_locations(28.6, 77.2)


def test_openmeteo_parses_weather_and_air_quality():
    def fake_get(url, params=None, headers=None):
        if "archive-api" in url:
            return {
                "hourly": {
                    "time": ["2026-11-20T00:00", "2026-11-20T01:00"],
                    "temperature_2m": [15.5, 14.9],
                    "relative_humidity_2m": [70, 74],
                    "wind_speed_10m": [6.0, 5.5],
                    "wind_direction_10m": [210, 200],
                    "precipitation": [0.0, 0.2],
                }
            }
        return {"hourly": {"time": ["2026-11-20T00:00"], "pm2_5": [98.0]}}

    client = OpenMeteoClient(get_json=fake_get)
    weather = client.fetch_weather(28.6, 77.2, "2026-11-20", "2026-11-20")
    assert list(weather.columns) == [
        "ts", "temperature_c", "rh_pct", "wind_speed_kmh", "wind_dir_deg", "precipitation_mm"
    ]
    assert len(weather) == 2
    assert pd.Timestamp(weather["ts"].iloc[0]) == pd.Timestamp("2026-11-20 00:00", tz="UTC")
    air = client.fetch_air_quality_history(28.6, 77.2, "2026-11-20", "2026-11-20")
    assert list(air.columns) == ["ts", "cams_pm25"]
    assert air["cams_pm25"].iloc[0] == 98.0


def test_openmeteo_raises_on_api_error():
    client = OpenMeteoClient(get_json=lambda *a, **k: {"error": True, "reason": "limit"})
    with pytest.raises(SourceError):
        client.fetch_weather(28.6, 77.2, "2026-11-20", "2026-11-20")
