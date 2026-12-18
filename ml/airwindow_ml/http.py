"""HTTP API (payload v2) response helpers for Member B routes."""

from __future__ import annotations

import json
from typing import Any

DEFAULT_HEADERS = {
    "Content-Type": "application/json",
    "Cache-Control": "no-store",
}


def json_response(status_code: int, payload: Any, headers: dict[str, str] | None = None) -> dict:
    """Build an API Gateway HTTP API response with a JSON body."""
    return {
        "statusCode": int(status_code),
        "headers": {**DEFAULT_HEADERS, **(headers or {})},
        "body": json.dumps(payload, sort_keys=True),
    }


def parse_body(response: dict) -> Any:
    """Parse the JSON body of a handler response (used by tests and clients)."""
    return json.loads(response["body"])
