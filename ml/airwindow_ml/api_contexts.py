"""Runtime contexts for the estimate and eval routes (B6).

``Local*Context`` classes serve the routes offline from a versioned dataset and a
nightly metrics artifact. ``Aws*Context`` classes read station readings and EST#
items from DynamoDB, calibration from S3, and eval metrics from DynamoDB EVAL#
keys. All writes use conditional expressions so retries create no duplicates.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .backfill import load_dataset
from .config import ESTIMATE_MODEL_VERSION, ML_ROOT, REPO_ROOT, CityConfig
from .contexts import conditional_put
from .loso import load_calibration_file
from .spatial import Calibration
from .timeutil import to_utc

LATEST_CONDITION = "attribute_not_exists(PK) OR as_of < :as_of"


def _now(now: str | pd.Timestamp | None) -> pd.Timestamp:
    return to_utc(now) if now is not None else pd.Timestamp.now(tz="UTC")


class LocalEstimateContext:
    """Offline estimate context: annotations computed from a local dataset."""

    def __init__(
        self,
        city: CityConfig,
        dataset_dir: str | Path,
        calibration_file: str | Path | None = None,
        now: str | pd.Timestamp | None = None,
        output_path: str | Path | None = None,
        correlation_id: str = "estimate-local",
    ) -> None:
        self.city = city
        self.dataset_dir = Path(dataset_dir)
        self.calibration_file = Path(calibration_file) if calibration_file else None
        self._fixed_now = to_utc(now) if now is not None else None
        self.output_path = Path(output_path) if output_path else None
        self.correlation_id = correlation_id
        self.written: list[dict[str, Any]] = []
        self._readings: pd.DataFrame | None = None
        self._calibration: Calibration | None = None

    @classmethod
    def from_env(cls) -> LocalEstimateContext:
        return cls(
            city=CityConfig.load(os.environ.get("CITY_CONFIG")),
            dataset_dir=os.environ["LOCAL_DATASET_DIR"],
            calibration_file=os.environ.get("LOCAL_CALIBRATION_FILE"),
            now=os.environ.get("LOCAL_NOW"),
            output_path=os.environ.get("LOCAL_ESTIMATE_OUT"),
            correlation_id=os.environ.get("CORRELATION_ID", "estimate-local"),
        )

    def now(self) -> pd.Timestamp:
        return self._fixed_now if self._fixed_now is not None else _now(None)

    def load_readings(self) -> pd.DataFrame:
        if self._readings is None:
            readings = load_dataset(self.dataset_dir)["readings"]
            self._readings = readings[readings["ts"] <= self.now()].reset_index(drop=True)
        return self._readings

    def load_calibration(self) -> Calibration:
        if self._calibration is None:
            if self.calibration_file and self.calibration_file.exists():
                self._calibration = load_calibration_file(str(self.calibration_file))
            else:
                self._calibration = Calibration()
        return self._calibration

    def put_estimate(self, payload: dict[str, Any]) -> dict[str, bool]:
        self.written.append(payload)
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.output_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True) + "\n")
        return {"history_written": True, "latest_written": True}


class AwsEstimateContext:
    """AWS estimate context: readings and estimates in DynamoDB, calibration in S3."""

    def __init__(
        self,
        city: CityConfig,
        table_name: str,
        calibration_bucket: str | None = None,
        calibration_key: str = f"models/{ESTIMATE_MODEL_VERSION}/calibration.json",
        dynamo_client: Any = None,
        s3_client: Any = None,
        region: str | None = None,
        correlation_id: str = "estimate",
        lookback_readings: int = 200,
        now_fn: Any = None,
    ) -> None:
        self.city = city
        self.table_name = table_name
        self.calibration_bucket = calibration_bucket
        self.calibration_key = calibration_key
        self.correlation_id = correlation_id
        self.lookback_readings = lookback_readings
        self._now_fn = now_fn
        if dynamo_client is None or (s3_client is None and calibration_bucket):
            import boto3  # lazy import so offline mode needs no AWS SDK

            dynamo_client = dynamo_client or boto3.client("dynamodb", region_name=region)
            if s3_client is None and calibration_bucket:
                s3_client = boto3.client("s3", region_name=region)
        self._dynamo = dynamo_client
        self._s3 = s3_client
        self._calibration: Calibration | None = None

    @classmethod
    def from_env(cls) -> AwsEstimateContext:
        return cls(
            city=CityConfig.load(os.environ.get("CITY_CONFIG")),
            table_name=os.environ.get("DYNAMO_TABLE", "AirWindow"),
            calibration_bucket=os.environ.get("MODELS_BUCKET"),
            calibration_key=os.environ.get(
                "CALIBRATION_KEY", f"models/{ESTIMATE_MODEL_VERSION}/calibration.json"
            ),
            region=os.environ.get("AWS_REGION"),
            correlation_id=os.environ.get("CORRELATION_ID", "estimate"),
        )

    def now(self) -> pd.Timestamp:
        if self._now_fn is not None:
            return to_utc(self._now_fn())
        return _now(None)

    def load_readings(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for station in self.city.stations:
            response = self._dynamo.query(
                TableName=self.table_name,
                KeyConditionExpression="PK = :pk AND begins_with(SK, :prefix)",
                ExpressionAttributeValues={
                    ":pk": {"S": f"STN#{station.station_id}"},
                    ":prefix": {"S": "TS#"},
                },
                ScanIndexForward=False,
                Limit=self.lookback_readings,
            )
            for item in response.get("Items", []):
                ts_value = (item.get("ts") or {}).get("S")
                if ts_value is None:
                    ts_value = item["SK"]["S"].removeprefix("TS#")
                raw_value = item.get("pm25")
                if raw_value is None:
                    continue
                value = float(raw_value["N"]) if "N" in raw_value else float(raw_value["S"])
                quality = 1.0
                if "quality" in item:
                    quality_attr = item["quality"]
                    quality = (
                        float(quality_attr["N"]) if "N" in quality_attr
                        else float(quality_attr["S"])
                    )
                rows.append(
                    {
                        "station_id": station.station_id,
                        "ts": to_utc(ts_value),
                        "pm25": value,
                        "source": (item.get("source") or {}).get("S", "openaq"),
                        "quality": quality,
                    }
                )
        if not rows:
            return pd.DataFrame(columns=["station_id", "ts", "pm25", "source", "quality"])
        frame = pd.DataFrame(rows)
        return frame.sort_values(["ts", "station_id"], kind="mergesort").reset_index(drop=True)

    def load_calibration(self) -> Calibration:
        if self._calibration is not None:
            return self._calibration
        calibration = Calibration()
        if self.calibration_bucket and self._s3 is not None:
            try:
                response = self._s3.get_object(
                    Bucket=self.calibration_bucket, Key=self.calibration_key
                )
                raw = json.loads(response["Body"].read().decode("utf-8"))
                calibration = Calibration.from_dict(raw.get("calibration", raw))
            except Exception:  # missing calibration falls back to defaults, never blocks serving
                calibration = Calibration()
        self._calibration = calibration
        return calibration

    def put_estimate(self, payload: dict[str, Any]) -> dict[str, bool]:
        payload_json = json.dumps(payload, sort_keys=True)
        history_item = {
            "PK": {"S": f"GROUND#{payload['ground_id']}"},
            "SK": {"S": f"EST#{payload['as_of']}"},
            "ts": {"S": payload["as_of"]},
            "as_of": {"S": payload["as_of"]},
            "ground_id": {"S": payload["ground_id"]},
            "pm25_mean": {"N": repr(float(payload["pm25_mean"]))},
            "trust": {"S": payload["trust"]},
            "data_age_min": {"N": str(int(payload["data_age_min"]))},
            "model_version": {"S": payload["model_version"]},
            "correlation_id": {"S": payload["correlation_id"]},
            "payload": {"S": payload_json},
        }
        history_written = conditional_put(self._dynamo, self.table_name, history_item)

        latest_item = {**history_item, "SK": {"S": "EST#LATEST"}}
        latest_written = False
        try:
            self._dynamo.put_item(
                TableName=self.table_name,
                Item=latest_item,
                ConditionExpression=LATEST_CONDITION,
                ExpressionAttributeValues={":as_of": {"S": payload["as_of"]}},
            )
            latest_written = True
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code != "ConditionalCheckFailedException":
                raise
        return {"history_written": history_written, "latest_written": latest_written}


class LocalEvalContext:
    """Offline eval context backed by a nightly metrics JSON artifact."""

    def __init__(
        self,
        eval_file: str | Path,
        correlation_id: str = "eval-local",
        now: str | pd.Timestamp | None = None,
    ) -> None:
        self.eval_file = Path(eval_file)
        self.correlation_id = correlation_id
        self._fixed_now = to_utc(now) if now is not None else None

    @classmethod
    def from_env(cls) -> LocalEvalContext:
        default_file = REPO_ROOT / "docs" / "reports" / "nightly_metrics.json"
        return cls(
            eval_file=os.environ.get("EVAL_LOCAL_FILE", str(default_file)),
            correlation_id=os.environ.get("CORRELATION_ID", "eval-local"),
            now=os.environ.get("LOCAL_NOW"),
        )

    def now(self) -> pd.Timestamp:
        return self._fixed_now if self._fixed_now is not None else _now(None)

    def load_eval_items(self) -> list[dict[str, Any]]:
        if not self.eval_file.exists():
            return []
        raw = json.loads(self.eval_file.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("eval_items", [])
        simplified: list[dict[str, Any]] = []
        for item in items:
            if "value" in item and "PK" in item:
                simplified.append(
                    {
                        "PK": str(item["PK"]),
                        "SK": str(item["SK"]),
                        "model_version": str(item.get("model_version", "")),
                        "date": str(item.get("date", "")),
                        "name": str(item.get("name", "")),
                        "value": float(item["value"]),
                        "unit": str(item.get("unit", "")),
                    }
                )
        return simplified


class AwsEvalContext:
    """AWS eval context: scans DynamoDB EVAL# metric items."""

    def __init__(
        self,
        table_name: str,
        dynamo_client: Any = None,
        region: str | None = None,
        correlation_id: str = "eval",
        now: str | pd.Timestamp | None = None,
    ) -> None:
        self.table_name = table_name
        self.correlation_id = correlation_id
        self._fixed_now = to_utc(now) if now is not None else None
        if dynamo_client is None:
            import boto3

            dynamo_client = boto3.client("dynamodb", region_name=region)
        self._dynamo = dynamo_client

    @classmethod
    def from_env(cls) -> AwsEvalContext:
        return cls(
            table_name=os.environ.get("DYNAMO_TABLE", "AirWindow"),
            region=os.environ.get("AWS_REGION"),
            correlation_id=os.environ.get("CORRELATION_ID", "eval"),
            now=os.environ.get("LOCAL_NOW"),
        )

    def now(self) -> pd.Timestamp:
        return self._fixed_now if self._fixed_now is not None else _now(None)

    def load_eval_items(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        exclusive_start: dict[str, Any] | None = None
        while True:
            kwargs: dict[str, Any] = {
                "TableName": self.table_name,
                "FilterExpression": "begins_with(PK, :pk) AND begins_with(SK, :sk)",
                "ExpressionAttributeValues": {
                    ":pk": {"S": "EVAL#"},
                    ":sk": {"S": "METRIC#"},
                },
            }
            if exclusive_start:
                kwargs["ExclusiveStartKey"] = exclusive_start
            response = self._dynamo.scan(**kwargs)
            for item in response.get("Items", []):
                pk = item.get("PK", {}).get("S", "")
                sk = item.get("SK", {}).get("S", "")
                if not pk.startswith("EVAL#") or not sk.startswith("METRIC#"):
                    continue
                name = (item.get("name") or {}).get("S") or sk.removeprefix(
                    "METRIC#"
                ).split("#", 1)[-1]
                items.append(
                    {
                        "PK": pk,
                        "SK": sk,
                        "model_version": (item.get("model_version") or {}).get("S")
                        or pk.removeprefix("EVAL#"),
                        "date": (item.get("date") or {}).get("S")
                        or sk.removeprefix("METRIC#").split("#", 1)[0],
                        "name": name,
                        "value": float(item["value"]["N"]),
                        "unit": (item.get("unit") or {}).get("S", ""),
                    }
                )
            exclusive_start = response.get("LastEvaluatedKey")
            if not exclusive_start:
                break
        return items


def latest_eval_date(eval_items: list[dict[str, Any]]) -> str | None:
    dates = sorted({item["date"] for item in eval_items if item.get("date")})
    return dates[-1] if dates else None


def export_calibration_json(path: str | Path, calibration: Calibration) -> None:
    """Write calibration parameters for the estimate Lambda to load from S3."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(calibration.to_dict(), indent=2) + "\n", encoding="utf-8")


def default_estimate_output_dir() -> Path:
    return ML_ROOT / "artifacts" / "local"

