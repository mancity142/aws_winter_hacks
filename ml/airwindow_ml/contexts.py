"""Storage and runtime contexts for Member B Lambdas.

``LocalForecastContext`` runs the forecast Lambda fully offline from a versioned
dataset directory and a local model directory. ``AwsForecastContext`` reads
estimates from DynamoDB, weather and CAMS input from S3, loads the model from S3,
and writes forecast items with conditional writes (no duplicates on retry).
"""

from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from .backfill import load_dataset
from .config import FORECAST_MODEL_VERSION, ML_ROOT, CityConfig
from .estimates import compute_ground_estimates
from .forecast import QuantileForecaster
from .loso import load_calibration_file
from .qc import annotate_readings
from .spatial import Calibration
from .timeutil import to_utc

CONDITION_EXPRESSION = "attribute_not_exists(PK) AND attribute_not_exists(SK)"


def conditional_put(dynamo_client: Any, table_name: str, item: dict[str, Any]) -> bool:
    """Write an item only when PK and SK do not exist. Returns True when written."""
    try:
        dynamo_client.put_item(
            TableName=table_name, Item=item, ConditionExpression=CONDITION_EXPRESSION
        )
        return True
    except Exception as exc:  # botocore ClientError without importing botocore
        code = getattr(exc, "response", {}).get("Error", {}).get("Code")
        if code == "ConditionalCheckFailedException":
            return False
        raise


class LocalForecastContext:
    """Offline forecast context backed by a local dataset and model directory."""

    def __init__(
        self,
        city: CityConfig,
        dataset_dir: str | Path,
        model_dir: str | Path,
        output_path: str | Path,
        calibration_file: str | Path | None = None,
        correlation_id: str = "local-forecast",
    ) -> None:
        self.city = city
        self.dataset_dir = Path(dataset_dir)
        self.model_dir = Path(model_dir)
        self.output_path = Path(output_path)
        self.calibration_file = Path(calibration_file) if calibration_file else None
        self.correlation_id = correlation_id
        self._frames: dict[str, pd.DataFrame] | None = None
        self._estimates: pd.DataFrame | None = None

    @classmethod
    def from_env(cls) -> LocalForecastContext:
        return cls(
            city=CityConfig.load(os.environ.get("CITY_CONFIG")),
            dataset_dir=os.environ["LOCAL_DATASET_DIR"],
            model_dir=os.environ.get(
                "LOCAL_MODEL_DIR", str(ML_ROOT / "models" / FORECAST_MODEL_VERSION)
            ),
            output_path=os.environ.get(
                "LOCAL_FORECAST_OUT", str(ML_ROOT / "artifacts" / "local" / "forecasts.jsonl")
            ),
            calibration_file=os.environ.get("LOCAL_CALIBRATION_FILE"),
            correlation_id=os.environ.get("CORRELATION_ID", "local-forecast"),
        )

    def _load_frames(self) -> dict[str, pd.DataFrame]:
        if self._frames is None:
            self._frames = load_dataset(self.dataset_dir)
        return self._frames

    def load_model(self) -> QuantileForecaster:
        return QuantileForecaster.load(self.model_dir)

    def load_estimates(self) -> pd.DataFrame:
        if self._estimates is None:
            calibration = (
                load_calibration_file(str(self.calibration_file))
                if self.calibration_file and self.calibration_file.exists()
                else Calibration()
            )
            annotated = annotate_readings(self._load_frames()["readings"])
            self._estimates = compute_ground_estimates(
                self.city, annotated, calibration=calibration
            )
        return self._estimates

    def load_weather(self) -> pd.DataFrame:
        return self._load_frames()["weather"]

    def load_cams(self) -> pd.DataFrame:
        return self._load_frames()["cams"]

    def put_forecast(self, payload: dict[str, Any]) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


class AwsForecastContext:
    """AWS forecast context: DynamoDB estimates, S3 weather/CAMS and models."""

    def __init__(
        self,
        city: CityConfig,
        models_bucket: str,
        model_prefix: str,
        dataset_bucket: str,
        weather_key: str,
        cams_key: str,
        table_name: str,
        s3_client: Any = None,
        dynamo_client: Any = None,
        correlation_id: str = "forecast",
        region: str | None = None,
    ) -> None:
        self.city = city
        self.models_bucket = models_bucket
        self.model_prefix = model_prefix.strip("/")
        self.dataset_bucket = dataset_bucket
        self.weather_key = weather_key
        self.cams_key = cams_key
        self.table_name = table_name
        self.correlation_id = correlation_id
        if s3_client is None or dynamo_client is None:
            import boto3  # lazy import: offline tests need no AWS SDK

            s3_client = s3_client or boto3.client("s3", region_name=region)
            dynamo_client = dynamo_client or boto3.client("dynamodb", region_name=region)
        self._s3 = s3_client
        self._dynamo = dynamo_client

    @classmethod
    def from_env(cls) -> AwsForecastContext:
        return cls(
            city=CityConfig.load(os.environ.get("CITY_CONFIG")),
            models_bucket=os.environ["MODELS_BUCKET"],
            model_prefix=os.environ.get("MODEL_PREFIX", f"models/{FORECAST_MODEL_VERSION}"),
            dataset_bucket=os.environ["DATASET_BUCKET"],
            weather_key=os.environ.get("WEATHER_KEY", "latest/weather.csv.gz"),
            cams_key=os.environ.get("CAMS_KEY", "latest/cams.csv.gz"),
            table_name=os.environ.get("DYNAMO_TABLE", "AirWindow"),
            correlation_id=os.environ.get("CORRELATION_ID", "forecast"),
            region=os.environ.get("AWS_REGION"),
        )

    def load_model(self) -> QuantileForecaster:
        listing = self._s3.list_objects_v2(
            Bucket=self.models_bucket, Prefix=f"{self.model_prefix}/"
        )
        keys = [
            item["Key"]
            for item in listing.get("Contents", [])
            if not item["Key"].endswith("/")
        ]
        if not keys:
            raise FileNotFoundError(
                f"no model files under s3://{self.models_bucket}/{self.model_prefix}/"
            )
        directory = tempfile.mkdtemp(prefix="airwindow-model-")
        for key in keys:
            response = self._s3.get_object(Bucket=self.models_bucket, Key=key)
            filename = key.rsplit("/", 1)[-1]
            Path(directory, filename).write_bytes(response["Body"].read())
        return QuantileForecaster.load(directory)

    def load_estimates(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for ground in self.city.grounds:
            response = self._dynamo.query(
                TableName=self.table_name,
                KeyConditionExpression="PK = :pk AND begins_with(SK, :prefix)",
                ExpressionAttributeValues={
                    ":pk": {"S": f"GROUND#{ground.ground_id}"},
                    ":prefix": {"S": "EST#"},
                },
                ScanIndexForward=False,
                Limit=96,
            )
            for item in response.get("Items", []):
                if "ts" not in item or "pm25_mean" not in item:
                    continue
                rows.append(
                    {
                        "ts": to_utc(item["ts"]["S"]),
                        "ground_id": ground.ground_id,
                        "pm25_mean": float(item["pm25_mean"]["N"]),
                    }
                )
        return pd.DataFrame(rows, columns=["ts", "ground_id", "pm25_mean"])

    def _read_csv_gz(self, key: str) -> pd.DataFrame:
        response = self._s3.get_object(Bucket=self.dataset_bucket, Key=key)
        frame = pd.read_csv(io.BytesIO(response["Body"].read()), compression="gzip")
        if "ts" in frame.columns:
            frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
        return frame

    def load_weather(self) -> pd.DataFrame:
        return self._read_csv_gz(self.weather_key)

    def load_cams(self) -> pd.DataFrame:
        return self._read_csv_gz(self.cams_key)

    def put_forecast(self, payload: dict[str, Any]) -> bool:
        item = {
            "PK": {"S": f"GROUND#{payload['ground_id']}"},
            "SK": {"S": f"FCST#{payload['issued_at']}#{payload['target_ts']}"},
            "ts": {"S": payload["target_ts"]},
            "issued_at": {"S": payload["issued_at"]},
            "ground_id": {"S": payload["ground_id"]},
            "model_version": {"S": payload["model_version"]},
            "correlation_id": {"S": payload["correlation_id"]},
            "payload": {"S": json.dumps(payload, sort_keys=True)},
        }
        return conditional_put(self._dynamo, self.table_name, item)
