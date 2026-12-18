"""LightGBM quantile forecaster for the next 12 to 24 hours (B4).

Trains one LightGBM quantile model per quantile (p10, p50, p90) with the
horizon as a feature, enforces monotone quantiles by rearrangement, and offers
a rolling-origin backtest against persistence, diurnal climatology and the raw
CAMS series.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import FORECAST_MODEL_VERSION, FORECAST_SCHEMA_VERSION
from .contracts import validate_forecast
from .features import FEATURE_COLUMNS, HORIZONS, META_COLUMNS
from .timeutil import iso_z


@dataclass(frozen=True)
class ForecasterParams:
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    num_boost_round: int = 150
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_data_in_leaf: int = 40
    feature_fraction: float = 0.9
    bagging_fraction: float = 0.9
    lambda_l2: float = 1.0
    seed: int = 42
    num_threads: int = 4


@dataclass
class QuantileForecaster:
    feature_cols: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    params: ForecasterParams = field(default_factory=ForecasterParams)
    boosters: dict[float, lgb.Booster] = field(default_factory=dict)
    model_version: str = FORECAST_MODEL_VERSION
    trained_until: str | None = None
    dataset_version: str | None = None

    def _lgb_params(self, quantile: float) -> dict[str, Any]:
        return {
            "objective": "quantile",
            "alpha": quantile,
            "metric": "quantile",
            "learning_rate": self.params.learning_rate,
            "num_leaves": self.params.num_leaves,
            "min_data_in_leaf": self.params.min_data_in_leaf,
            "feature_fraction": self.params.feature_fraction,
            "bagging_fraction": self.params.bagging_fraction,
            "bagging_freq": 1,
            "lambda_l2": self.params.lambda_l2,
            "seed": self.params.seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
            "num_threads": self.params.num_threads,
        }

    def fit(self, frame: pd.DataFrame) -> QuantileForecaster:
        data = frame.dropna(subset=self.feature_cols + ["target"])
        if len(data) < 50:
            raise ValueError(f"not enough training rows for the forecaster: {len(data)}")
        features = data[self.feature_cols].to_numpy(dtype=float)
        target = data["target"].to_numpy(dtype=float)
        self.boosters = {}
        for quantile in self.params.quantiles:
            dataset = lgb.Dataset(
                features, label=target, feature_name=self.feature_cols, free_raw_data=False
            )
            booster = lgb.train(
                self._lgb_params(quantile), dataset, num_boost_round=self.params.num_boost_round
            )
            self.boosters[float(quantile)] = booster
        return self

    def predict_quantiles(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict (n, 3) monotone quantiles ordered as the configured quantiles."""
        if not self.boosters:
            raise RuntimeError("forecaster is not fitted")
        features = frame[self.feature_cols].to_numpy(dtype=float)
        columns = [
            self.boosters[float(q)].predict(features) for q in self.params.quantiles
        ]
        predictions = np.column_stack(columns)
        # rearrangement enforces p10 <= p50 <= p90 for every row
        return np.sort(predictions, axis=1)

    def save(self, model_dir: str | Path) -> Path:
        directory = Path(model_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for quantile, booster in self.boosters.items():
            tag = f"{int(round(quantile * 100)):03d}"
            booster.save_model(str(directory / f"model_q{tag}.txt"))
        metadata = {
            "feature_cols": list(self.feature_cols),
            "params": asdict(self.params),
            "quantiles": [float(q) for q in self.params.quantiles],
            "model_version": self.model_version,
            "trained_until": self.trained_until,
            "dataset_version": self.dataset_version,
            "model_files": {
                str(float(q)): f"model_q{int(round(q * 100)):03d}.txt"
                for q in self.params.quantiles
            },
        }
        (directory / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        return directory

    @classmethod
    def load(cls, model_dir: str | Path) -> QuantileForecaster:
        directory = Path(model_dir)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        raw_params = metadata.get("params", {})
        if "quantiles" in raw_params:
            raw_params["quantiles"] = tuple(raw_params["quantiles"])
        params = ForecasterParams(**raw_params)
        boosters = {
            float(q): lgb.Booster(model_file=str(directory / filename))
            for q, filename in metadata["model_files"].items()
        }
        return cls(
            feature_cols=list(metadata["feature_cols"]),
            params=params,
            boosters=boosters,
            model_version=metadata.get("model_version", FORECAST_MODEL_VERSION),
            trained_until=metadata.get("trained_until"),
            dataset_version=metadata.get("dataset_version"),
        )


def _pinball(y: np.ndarray, prediction: np.ndarray, quantile: float) -> float:
    difference = y - prediction
    return float(np.mean(np.maximum(quantile * difference, (quantile - 1.0) * difference)))


def _pinball_average(
    y: np.ndarray, predictions: np.ndarray, quantiles: tuple[float, ...]
) -> float:
    return float(
        np.mean([_pinball(y, predictions[:, index], q) for index, q in enumerate(quantiles)])
    )


def _point_pinball_average(y: np.ndarray, point: np.ndarray, quantiles: tuple[float, ...]) -> float:
    return float(np.mean([_pinball(y, point, q) for q in quantiles]))


def _score_quantiles(
    y: np.ndarray, predictions: np.ndarray, quantiles: tuple[float, ...]
) -> dict[str, float]:
    p50_index = list(quantiles).index(0.5) if 0.5 in quantiles else 1
    p10_index = list(quantiles).index(0.1)
    p90_index = list(quantiles).index(0.9)
    covered = (y >= predictions[:, p10_index]) & (y <= predictions[:, p90_index])
    return {
        "mae": round(float(np.mean(np.abs(y - predictions[:, p50_index]))), 2),
        "pinball": round(_pinball_average(y, predictions, quantiles), 3),
        "coverage80": round(float(covered.mean()), 4),
    }


def _score_point(
    y: np.ndarray, point: np.ndarray, quantiles: tuple[float, ...]
) -> dict[str, float]:
    return {
        "mae": round(float(np.mean(np.abs(y - point))), 2),
        "pinball": round(_point_pinball_average(y, point, quantiles), 3),
    }


def _skill(model_value: float, baseline_value: float) -> float | None:
    if baseline_value == 0:
        return None
    return round(100.0 * (1.0 - model_value / baseline_value), 2)


def rolling_origin_backtest(
    frame: pd.DataFrame,
    model_version: str = FORECAST_MODEL_VERSION,
    dataset_version: str | None = None,
    n_origins: int = 8,
    step_days: int = 2,
    params: ForecasterParams = ForecasterParams(),
) -> dict[str, Any]:
    """Expanding-window rolling-origin backtest with three baselines."""
    required = set(FEATURE_COLUMNS) | {"issue_ts", "target_ts", "horizon", "target"}
    if not required <= set(frame.columns):
        missing = sorted(required - set(frame.columns))
        raise ValueError(f"backtest frame is missing columns: {missing}")
    data = frame.dropna(subset=FEATURE_COLUMNS + ["target"]).copy()
    if data.empty:
        raise ValueError("backtest frame is empty")
    counts = data.groupby("issue_ts")["horizon"].nunique()
    complete = sorted(counts[counts == len(HORIZONS)].index)
    if not complete:
        raise ValueError("no issue time has a complete 24-hour horizon set")
    last_issue = complete[-1]
    origins: list[pd.Timestamp] = []
    for k in range(n_origins - 1, -1, -1):
        candidate = last_issue - pd.Timedelta(days=k * step_days)
        if candidate in complete:
            origins.append(candidate)

    per_origin: list[dict[str, Any]] = []
    chunks: list[pd.DataFrame] = []
    for origin in origins:
        train = data[data["target_ts"] <= origin]
        test = data[data["issue_ts"] == origin].copy()
        if len(train) < 500 or test.empty:
            continue
        climatology = train.groupby("target_hour_ist")["target"].mean()
        fallback = float(train["target"].mean())
        model = QuantileForecaster(
            feature_cols=list(FEATURE_COLUMNS),
            params=params,
            model_version=model_version,
            trained_until=iso_z(origin),
            dataset_version=dataset_version,
        ).fit(train)
        predictions = model.predict_quantiles(test)
        test["p10"] = predictions[:, 0]
        test["p50"] = predictions[:, 1]
        test["p90"] = predictions[:, 2]
        test["persistence"] = test["est_lag0"].to_numpy(dtype=float)
        test["climatology"] = (
            test["target_hour_ist"].map(climatology).fillna(fallback).to_numpy(dtype=float)
        )
        test["cams"] = test["cams_target"].to_numpy(dtype=float)
        y = test["target"].to_numpy(dtype=float)
        preds = test[["p10", "p50", "p90"]].to_numpy(dtype=float)
        model_score = _score_quantiles(y, preds, params.quantiles)
        baseline_scores = {
            name: _score_point(y, test[name].to_numpy(dtype=float), params.quantiles)
            for name in ("persistence", "climatology", "cams")
        }
        per_origin.append(
            {
                "origin": iso_z(origin),
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "model": model_score,
                "baselines": baseline_scores,
            }
        )
        chunks.append(test)

    if not chunks:
        raise ValueError("no rolling origin had enough training rows")
    combined = pd.concat(chunks, ignore_index=True)
    y = combined["target"].to_numpy(dtype=float)
    preds = combined[["p10", "p50", "p90"]].to_numpy(dtype=float)
    overall_model = _score_quantiles(y, preds, params.quantiles)
    overall_baselines = {
        name: _score_point(y, combined[name].to_numpy(dtype=float), params.quantiles)
        for name in ("persistence", "climatology", "cams")
    }
    skill = {
        f"mae_vs_{name}_pct": _skill(overall_model["mae"], overall_baselines[name]["mae"])
        for name in overall_baselines
    }
    for name in overall_baselines:
        skill[f"pinball_vs_{name}_pct"] = _skill(
            overall_model["pinball"], overall_baselines[name]["pinball"]
        )

    per_horizon: list[dict[str, Any]] = []
    for horizon, group in combined.groupby("horizon", sort=True):
        y_h = group["target"].to_numpy(dtype=float)
        per_horizon.append(
            {
                "horizon_h": int(horizon),
                "n": int(len(group)),
                "model_mae": round(float(np.mean(np.abs(y_h - group["p50"].to_numpy()))), 2),
                "persistence_mae": round(
                    float(np.mean(np.abs(y_h - group["persistence"].to_numpy()))), 2
                ),
                "climatology_mae": round(
                    float(np.mean(np.abs(y_h - group["climatology"].to_numpy()))), 2
                ),
                "cams_mae": round(float(np.mean(np.abs(y_h - group["cams"].to_numpy()))), 2),
                "model_pinball": round(
                    _pinball_average(
                        y_h, group[["p10", "p50", "p90"]].to_numpy(dtype=float), params.quantiles
                    ),
                    3,
                ),
            }
        )

    return {
        "schema_version": "1.0",
        "model_version": model_version,
        "dataset_version": dataset_version,
        "quantiles": [float(q) for q in params.quantiles],
        "horizons": list(HORIZONS),
        "n_origins": len(per_origin),
        "origins": [item["origin"] for item in per_origin],
        "n_predictions": int(len(combined)),
        "overall": {
            "model": overall_model,
            "persistence": overall_baselines["persistence"],
            "climatology": overall_baselines["climatology"],
            "cams": overall_baselines["cams"],
            "skill": skill,
            "beats_all_baselines": bool(
                all(
                    overall_model["mae"] < overall_baselines[name]["mae"]
                    for name in overall_baselines
                )
                and all(
                    overall_model["pinball"] < overall_baselines[name]["pinball"]
                    for name in overall_baselines
                )
            ),
        },
        "per_origin": per_origin,
        "per_horizon": per_horizon,
    }


def train_final_model(
    frame: pd.DataFrame,
    model_dir: str | Path,
    model_version: str = FORECAST_MODEL_VERSION,
    dataset_version: str | None = None,
    params: ForecasterParams = ForecasterParams(),
    trained_until: str | None = None,
) -> tuple[QuantileForecaster, dict[str, Any]]:
    """Fit on every complete row and save model files plus metadata."""
    data = frame.dropna(subset=FEATURE_COLUMNS + ["target"])
    if data.empty:
        raise ValueError("no training rows for the final model")
    cutoff = trained_until or iso_z(data["target_ts"].max())
    model = QuantileForecaster(
        feature_cols=list(FEATURE_COLUMNS),
        params=params,
        model_version=model_version,
        trained_until=cutoff,
        dataset_version=dataset_version,
    ).fit(data)
    directory = model.save(model_dir)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    metadata["training_rows"] = int(len(data))
    metadata["target_start"] = iso_z(data["target_ts"].min())
    metadata["target_end"] = iso_z(data["target_ts"].max())
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return model, metadata


def build_forecast_payloads(
    issue_rows: pd.DataFrame,
    predictions: np.ndarray,
    model_version: str,
    correlation_id: str,
) -> list[dict[str, Any]]:
    """Convert model predictions for one issue time into Forecast contract payloads."""
    if len(issue_rows) != len(predictions):
        raise ValueError("issue rows and predictions length mismatch")
    ordered = issue_rows.reset_index(drop=True)
    payloads: list[dict[str, Any]] = []
    for index, row in ordered.iterrows():
        p10 = round(max(0.0, float(predictions[index, 0])), 2)
        p50 = round(max(p10, float(predictions[index, 1])), 2)
        p90 = round(max(p50, float(predictions[index, 2])), 2)
        payload = {
            "schema_version": FORECAST_SCHEMA_VERSION,
            "ground_id": str(row["ground_id"]),
            "issued_at": iso_z(row["issue_ts"]),
            "target_ts": iso_z(row["target_ts"]),
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "model_version": model_version,
            "correlation_id": correlation_id,
        }
        validate_forecast(payload)
        payloads.append(payload)
    return payloads


def forecast_metrics_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Compact scorecard view of a backtest report for DynamoDB EVAL# metrics."""
    overall = report["overall"]
    return {
        "forecast_mae": overall["model"]["mae"],
        "forecast_pinball": overall["model"]["pinball"],
        "forecast_coverage80": overall["model"]["coverage80"],
        "forecast_persistence_mae": overall["persistence"]["mae"],
        "forecast_climatology_mae": overall["climatology"]["mae"],
        "forecast_cams_mae": overall["cams"]["mae"],
        "forecast_mae_skill_vs_persistence_pct": overall["skill"]["mae_vs_persistence_pct"],
        "forecast_mae_skill_vs_climatology_pct": overall["skill"]["mae_vs_climatology_pct"],
        "forecast_mae_skill_vs_cams_pct": overall["skill"]["mae_vs_cams_pct"],
    }


__all__ = [
    "META_COLUMNS",
    "ForecasterParams",
    "QuantileForecaster",
    "build_forecast_payloads",
    "forecast_metrics_summary",
    "rolling_origin_backtest",
    "train_final_model",
]
