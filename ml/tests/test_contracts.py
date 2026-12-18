"""Tests for the frozen Estimate and Forecast contracts."""

from __future__ import annotations

import copy
import json

import pytest
from jsonschema import Draft202012Validator

from airwindow_ml.contracts import (
    CONTRACT_DIR,
    ContractError,
    load_schema,
    validate_estimate,
    validate_forecast,
)


def valid_estimate() -> dict:
    return {
        "schema_version": "1.0",
        "ground_id": "g1",
        "as_of": "2026-12-18T09:15:00Z",
        "pm25_mean": 138.0,
        "p10": 118.0,
        "p90": 165.0,
        "data_age_min": 35,
        "trust": "medium",
        "contributors": [
            {"station_id": "DL-ITO", "distance_km": 3.2, "age_min": 35, "weight": 0.6},
            {"station_id": "DL-RK-PURAM", "distance_km": 5.1, "age_min": 12, "weight": 0.4},
        ],
        "model_version": "est-0.3.1",
        "correlation_id": "run-9f2a",
    }


def valid_forecast() -> dict:
    return {
        "schema_version": "1.0",
        "ground_id": "g1",
        "issued_at": "2026-12-18T09:00:00Z",
        "target_ts": "2026-12-18T15:00:00Z",
        "p10": 95.0,
        "p50": 122.0,
        "p90": 160.0,
        "model_version": "fc-0.2.0",
        "correlation_id": "run-9f2a",
    }


def test_schema_files_are_valid_draft_2020_12():
    for path in sorted(CONTRACT_DIR.glob("*.schema.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
    assert load_schema("estimate")["title"] == "Estimate"
    assert load_schema("forecast")["title"] == "Forecast"


def test_valid_payloads_pass():
    assert validate_estimate(valid_estimate()) == valid_estimate()
    assert validate_forecast(valid_forecast()) == valid_forecast()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("correlation_id"),
        lambda p: p.update(trust="very-high"),
        lambda p: p.update(pm25_mean=100.0),  # below p10
        lambda p: p.update(p90=120.0),  # below mean
        lambda p: p.update(p10=-1.0),
        lambda p: p.update(schema_version="0.9"),
        lambda p: p.update(model_version="forecast-1"),
        lambda p: p.update(extra_field=True),
        lambda p: p.update(as_of="not-a-timestamp"),
        lambda p: p.update(data_age_min=-5),
        lambda p: p.update(contributors=[]),
    ],
)
def test_invalid_estimate_is_rejected(mutate):
    payload = copy.deepcopy(valid_estimate())
    mutate(payload)
    with pytest.raises(ContractError):
        validate_estimate(payload)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("issued_at"),
        lambda p: p.update(p50=90.0),  # below p10
        lambda p: p.update(p90=100.0),  # below p50
        lambda p: p.update(target_ts="2026-12-18T08:00:00Z"),  # before issue time
        lambda p: p.update(model_version="est-0.2.0"),
        lambda p: p.update(extra="x"),
        lambda p: p.update(p10=-5.0),
    ],
)
def test_invalid_forecast_is_rejected(mutate):
    payload = copy.deepcopy(valid_forecast())
    mutate(payload)
    with pytest.raises(ContractError):
        validate_forecast(payload)
