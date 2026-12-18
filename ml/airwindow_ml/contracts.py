"""Contract validation for Estimate and Forecast payloads.

Schemas live in docs/contracts/. Validation enforces both the JSON Schema and
the ordering invariants that JSON Schema cannot express.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from .timeutil import parse_iso

CONTRACT_DIR = Path(__file__).resolve().parents[2] / "docs" / "contracts"
CONTRACTS = {
    "estimate": "estimate.schema.json",
    "forecast": "forecast.schema.json",
}


class ContractError(ValueError):
    """Raised when a payload violates the shared contract."""


@cache
def load_schema(contract: str) -> dict[str, Any]:
    if contract not in CONTRACTS:
        raise KeyError(f"unknown contract: {contract}")
    path = CONTRACT_DIR / CONTRACTS[contract]
    import json

    return json.loads(path.read_text(encoding="utf-8"))


@cache
def _validator(contract: str) -> Draft202012Validator:
    schema = load_schema(contract)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _schema_errors(contract: str, payload: Any) -> list[str]:
    errors = sorted(_validator(contract).iter_errors(payload), key=lambda e: list(e.path))
    return [f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errors]


def validate_estimate(payload: dict[str, Any]) -> dict[str, Any]:
    errors = _schema_errors("estimate", payload)
    if errors:
        raise ContractError("invalid estimate: " + "; ".join(errors))
    if not payload["p10"] <= payload["pm25_mean"] <= payload["p90"]:
        raise ContractError("invalid estimate: require p10 <= pm25_mean <= p90")
    try:
        parse_iso(payload["as_of"])
    except ValueError as exc:
        raise ContractError(f"invalid estimate: bad as_of timestamp: {exc}") from exc
    return payload


def validate_forecast(payload: dict[str, Any]) -> dict[str, Any]:
    errors = _schema_errors("forecast", payload)
    if errors:
        raise ContractError("invalid forecast: " + "; ".join(errors))
    if not payload["p10"] <= payload["p50"] <= payload["p90"]:
        raise ContractError("invalid forecast: require p10 <= p50 <= p90")
    try:
        issued = parse_iso(payload["issued_at"])
        target = parse_iso(payload["target_ts"])
    except ValueError as exc:
        raise ContractError(f"invalid forecast: bad timestamp: {exc}") from exc
    if target <= issued:
        raise ContractError("invalid forecast: target_ts must be after issued_at")
    return payload


def validate(contract: str, payload: dict[str, Any]) -> dict[str, Any]:
    if contract == "estimate":
        return validate_estimate(payload)
    if contract == "forecast":
        return validate_forecast(payload)
    raise KeyError(f"unknown contract: {contract}")
