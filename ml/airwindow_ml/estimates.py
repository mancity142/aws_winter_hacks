"""Ground-level hourly estimate series used by forecasting and the nightly job."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .config import CityConfig
from .spatial import Calibration, SpatialParams, build_station_series, estimate_ground

_DEFAULT_PARAMS = SpatialParams()
_DEFAULT_CALIBRATION = Calibration()

ESTIMATE_COLUMNS = [
    "ts",
    "ground_id",
    "pm25_mean",
    "p10",
    "p90",
    "data_age_min",
    "trust",
    "n_contributors",
]


def compute_ground_estimates(
    city: CityConfig,
    annotated_readings: pd.DataFrame,
    calibration: Calibration = _DEFAULT_CALIBRATION,
    params: SpatialParams = _DEFAULT_PARAMS,
    step_hours: int = 1,
) -> pd.DataFrame:
    """Run the IDW estimator at every ground and every hour of the readings."""
    series_map = build_station_series(annotated_readings, city)
    if not series_map:
        return pd.DataFrame(columns=ESTIMATE_COLUMNS)
    stamps = sorted({stamp for series in series_map.values() for stamp in series.ts})
    grid = pd.date_range(
        stamps[0].floor("h"), stamps[-1].floor("h"), freq=f"{step_hours}h", tz="UTC"
    )
    rows: list[dict[str, Any]] = []
    for ground in city.grounds:
        for target in grid:
            estimate = estimate_ground(
                ground.ground_id,
                ground.lat,
                ground.lon,
                target,
                series_map,
                params=params,
                calibration=calibration,
            )
            if estimate is None:
                continue
            rows.append(
                {
                    "ts": target,
                    "ground_id": ground.ground_id,
                    "pm25_mean": estimate.pm25_mean,
                    "p10": estimate.p10,
                    "p90": estimate.p90,
                    "data_age_min": estimate.data_age_min,
                    "trust": estimate.trust,
                    "n_contributors": len(estimate.contributors),
                }
            )
    if not rows:
        return pd.DataFrame(columns=ESTIMATE_COLUMNS)
    return pd.DataFrame(rows, columns=ESTIMATE_COLUMNS)
