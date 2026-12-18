"""Quality-control rules for raw PM2.5 readings (Member B, deliverable B2).

Rules:
    invalid_value   missing, NaN or infinite value (fatal)
    out_of_range    outside the plausible sensor range in ug/m3 (fatal)
    stuck_sensor    last ``stuck_window`` values are identical (fatal, no new signal)
    neighbour_spike reading deviates strongly from the median of same-time neighbours
                    (kept with reduced quality weight)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

FATAL_FLAGS = frozenset({"invalid_value", "out_of_range", "stuck_sensor"})
FLAG_PENALTY = {
    "invalid_value": 1.0,
    "out_of_range": 1.0,
    "stuck_sensor": 0.5,
    "neighbour_spike": 0.5,
}


@dataclass(frozen=True)
class QcParams:
    pm25_min: float = 0.0
    pm25_max: float = 1000.0
    stuck_window: int = 6
    stuck_tolerance: float = 0.01
    spike_ratio: float = 2.0
    spike_abs: float = 80.0
    neighbour_min_count: int = 2


@dataclass(frozen=True)
class QcResult:
    flags: tuple[str, ...]
    quality: float

    @property
    def usable(self) -> bool:
        """True when the reading may contribute to an estimate."""
        return not any(flag in FATAL_FLAGS for flag in self.flags) and self.quality > 0.0

    @property
    def passed(self) -> bool:
        """True when no rule fired at all."""
        return len(self.flags) == 0


def check_reading(
    pm25: float | None,
    history: Sequence[float] = (),
    neighbours: Sequence[float] = (),
    params: QcParams = QcParams(),
) -> QcResult:
    """Apply every QC rule to one reading.

    history: previous values of the same station in chronological order (oldest first).
    neighbours: same-time PM2.5 values from other stations.
    """
    flags: list[str] = []
    if pm25 is None or not isinstance(pm25, (int, float, np.floating, np.integer)):
        flags.append("invalid_value")
    elif not math.isfinite(float(pm25)):
        flags.append("invalid_value")
    else:
        value = float(pm25)
        if value < params.pm25_min or value > params.pm25_max:
            flags.append("out_of_range")
        previous = [float(v) for v in history if v is not None and math.isfinite(float(v))]
        needed = params.stuck_window - 1
        if needed > 0 and len(previous) >= needed:
            tail = previous[-needed:]
            if all(abs(value - p) <= params.stuck_tolerance for p in tail):
                flags.append("stuck_sensor")
        if not flags:
            clean_neighbours = [
                float(v) for v in neighbours if v is not None and math.isfinite(float(v))
            ]
            if len(clean_neighbours) >= params.neighbour_min_count:
                median = float(np.median(clean_neighbours))
                deviation = abs(value - median)
                threshold = max(params.spike_abs, (params.spike_ratio - 1.0) * max(median, 10.0))
                if deviation > threshold:
                    flags.append("neighbour_spike")
    quality = max(0.0, 1.0 - sum(FLAG_PENALTY.get(flag, 0.0) for flag in flags))
    return QcResult(flags=tuple(flags), quality=round(quality, 4))


def annotate_readings(
    readings: pd.DataFrame,
    params: QcParams = QcParams(),
) -> pd.DataFrame:
    """Add qc_flags, quality and usable columns to a readings frame.

    Expected columns: station_id, ts, pm25, source, quality (raw quality is replaced
    by the QC quality score).
    """
    required = {"station_id", "ts", "pm25"}
    missing = required - set(readings.columns)
    if missing:
        raise ValueError(f"readings frame missing columns: {sorted(missing)}")
    out = readings.sort_values(["station_id", "ts"], kind="mergesort").reset_index(drop=True)
    pivot = out.pivot_table(index="ts", columns="station_id", values="pm25", aggfunc="last")
    pivot_values = pivot.to_numpy(dtype=float)
    ts_to_row = {stamp: i for i, stamp in enumerate(pivot.index)}
    columns = list(pivot.columns)

    flags_column: list[list[str]] = [[] for _ in range(len(out))]
    quality_column: list[float] = [1.0] * len(out)
    usable_column: list[bool] = [True] * len(out)

    for station_id, group in out.groupby("station_id", sort=True):
        values = group["pm25"].to_numpy(dtype=float)
        stamps = list(group["ts"])
        station_pos = columns.index(station_id)
        for offset, row_index in enumerate(group.index):
            start = max(0, offset - (params.stuck_window - 1))
            history = values[start:offset]
            row = pivot_values[ts_to_row[stamps[offset]]]
            neighbours = np.delete(row, station_pos)
            neighbours = neighbours[np.isfinite(neighbours)]
            result = check_reading(values[offset], history, neighbours, params)
            flags_column[row_index] = list(result.flags)
            quality_column[row_index] = result.quality
            usable_column[row_index] = result.usable

    out["qc_flags"] = flags_column
    out["quality"] = quality_column
    out["usable"] = usable_column
    return out
