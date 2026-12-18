"""Feature engineering for the quantile PM2.5 forecaster (B4).

One row per (ground, issue time, horizon). Issue features come from the ground
estimate history up to the issue time. Target features come from weather and the
raw CAMS PM2.5 series at the target time. The training target is the ground
estimate at the target time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CityConfig
from .timeutil import to_utc

HORIZONS = tuple(range(1, 25))
LAG_STEPS = (0, 1, 3, 6, 12, 24)

ISSUE_FEATURES = [
    "horizon",
    "est_lag0",
    "est_lag1",
    "est_lag3",
    "est_lag6",
    "est_lag12",
    "est_lag24",
    "est_roll6_mean",
    "est_roll12_mean",
    "est_roll24_mean",
    "est_roll24_std",
    "cams_issue",
]
TARGET_FEATURES = [
    "cams_target",
    "cams_delta",
    "temp_target",
    "rh_target",
    "wind_target",
    "precip_target",
    "target_hour_sin",
    "target_hour_cos",
    "doy_sin",
    "doy_cos",
]
FEATURE_COLUMNS = ISSUE_FEATURES + TARGET_FEATURES
META_COLUMNS = ["ground_id", "issue_ts", "target_ts", "target_hour_ist", "target"]


def _ground_base(
    ground_id: str,
    estimates: pd.DataFrame,
    weather: pd.DataFrame,
    cams: pd.DataFrame,
    utc_offset_hours: float,
) -> pd.DataFrame:
    est_frame = estimates[estimates["ground_id"] == ground_id].sort_values("ts")
    est = est_frame.set_index("ts")["pm25_mean"] if not est_frame.empty else pd.Series(
        dtype=float, index=pd.DatetimeIndex([], tz="UTC", name="ts")
    )
    cams_frame = cams[cams["ground_id"] == ground_id].sort_values("ts")
    cams_series = cams_frame.set_index("ts")["cams_pm25"] if not cams_frame.empty else pd.Series(
        dtype=float, index=pd.DatetimeIndex([], tz="UTC", name="ts")
    )
    weather_indexed = weather.sort_values("ts").set_index("ts")[
        ["temperature_c", "rh_pct", "wind_speed_kmh", "precipitation_mm"]
    ]
    starts = [s.index.min() for s in (est, cams_series, weather_indexed) if len(s)]
    ends = [s.index.max() for s in (est, cams_series, weather_indexed) if len(s)]
    if not starts:
        return pd.DataFrame()
    grid = pd.date_range(min(starts).floor("h"), max(ends).floor("h"), freq="h", tz="UTC")
    est = est.reindex(grid).interpolate(limit=6).ffill(limit=6)
    cams_series = cams_series.reindex(grid).interpolate(limit=12).ffill().bfill()
    weather_indexed = weather_indexed.reindex(grid).interpolate(limit=12).ffill().bfill()

    base = pd.DataFrame(index=grid)
    for lag in LAG_STEPS:
        base[f"est_lag{lag}"] = est.shift(lag)
    base["est_roll6_mean"] = est.rolling(6, min_periods=3).mean()
    base["est_roll12_mean"] = est.rolling(12, min_periods=6).mean()
    base["est_roll24_mean"] = est.rolling(24, min_periods=12).mean()
    base["est_roll24_std"] = est.rolling(24, min_periods=12).std()
    base["cams_issue"] = cams_series
    base["target"] = est
    base["target_hour_ist"] = (
        (grid.hour.to_numpy(dtype=int) + int(utc_offset_hours)) % 24
    )
    doy = grid.day_of_year.to_numpy(dtype=float)
    base["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    base["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    return base.join(weather_indexed)


def build_feature_frame(
    estimates: pd.DataFrame,
    weather: pd.DataFrame,
    cams: pd.DataFrame,
    city: CityConfig,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Build the supervised feature frame. Rows with missing targets are kept.

    Keep-target-missing lets the forecast Lambda issue forecasts for future
    target times that have weather and CAMS input but no estimate yet.
    """
    frames: list[pd.DataFrame] = []
    for ground in city.grounds:
        base = _ground_base(ground.ground_id, estimates, weather, cams, city.utc_offset_hours)
        if base.empty:
            continue
        for horizon in horizons:
            block = pd.DataFrame(index=base.index)
            block["ground_id"] = ground.ground_id
            block["issue_ts"] = base.index
            block["target_ts"] = base.index + pd.Timedelta(hours=horizon)
            block["horizon"] = float(horizon)
            for column in ISSUE_FEATURES:
                if column != "horizon":
                    block[column] = base[column].to_numpy()
            block["cams_target"] = base["cams_issue"].shift(-horizon).to_numpy()
            block["cams_delta"] = block["cams_target"] - block["cams_issue"]
            block["temp_target"] = base["temperature_c"].shift(-horizon).to_numpy()
            block["rh_target"] = base["rh_pct"].shift(-horizon).to_numpy()
            block["wind_target"] = base["wind_speed_kmh"].shift(-horizon).to_numpy()
            block["precip_target"] = base["precipitation_mm"].shift(-horizon).to_numpy()
            target_hour = (
                ((base.index + pd.Timedelta(hours=horizon)).hour.to_numpy(dtype=int)
                 + int(city.utc_offset_hours)) % 24
            )
            block["target_hour_ist"] = target_hour
            radians = 2.0 * np.pi * target_hour.astype(float) / 24.0
            block["target_hour_sin"] = np.sin(radians)
            block["target_hour_cos"] = np.cos(radians)
            block["doy_sin"] = base["doy_sin"].shift(-horizon).to_numpy()
            block["doy_cos"] = base["doy_cos"].shift(-horizon).to_numpy()
            block["target"] = base["target"].shift(-horizon).to_numpy()
            frames.append(block)
    if not frames:
        return pd.DataFrame(columns=META_COLUMNS + FEATURE_COLUMNS)
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.dropna(subset=ISSUE_FEATURES)
    frame["target_hour_ist"] = frame["target_hour_ist"].astype(int)
    frame = frame.sort_values(
        ["issue_ts", "ground_id", "horizon"], kind="mergesort"
    ).reset_index(drop=True)
    return frame[META_COLUMNS + FEATURE_COLUMNS]


def training_frame(
    estimates: pd.DataFrame,
    weather: pd.DataFrame,
    cams: pd.DataFrame,
    city: CityConfig,
) -> pd.DataFrame:
    """Feature frame with complete target features and targets, ready to fit."""
    frame = build_feature_frame(estimates, weather, cams, city)
    if frame.empty:
        return frame
    return frame.dropna(subset=FEATURE_COLUMNS + ["target"]).reset_index(drop=True)


def select_latest_issue(
    features: pd.DataFrame,
    horizon: int = 24,
    as_of: str | pd.Timestamp | None = None,
) -> pd.Timestamp | None:
    """Pick the latest issue time that has a complete set of horizons."""
    usable = features.dropna(subset=ISSUE_FEATURES + TARGET_FEATURES)
    if usable.empty:
        return None
    if as_of is not None:
        target = to_utc(as_of).floor("h")
        subset = usable[usable["issue_ts"] == target]
        counts = subset.groupby("issue_ts")["horizon"].nunique()
        return target if (not counts.empty and counts.iloc[0] == horizon) else None
    counts = usable.groupby("issue_ts")["horizon"].nunique()
    complete = sorted(counts[counts == horizon].index)
    return complete[-1] if complete else None
