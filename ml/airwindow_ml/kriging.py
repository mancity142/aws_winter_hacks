"""Ordinary Kriging and Gaussian Process spatial interpolators (B6 benchmark).

Both interpolators are implemented in NumPy with Haversine distances in km so the
accuracy-versus-latency tradeoff against time-aligned IDW is reproducible without
extra geostatistics dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spatial import haversine_km


def _pairwise_distances(coords: np.ndarray) -> np.ndarray:
    count = len(coords)
    distances = np.zeros((count, count), dtype=float)
    for i in range(count):
        if i + 1 < count:
            row = haversine_km(
                coords[i, 0], coords[i, 1], coords[i + 1 :, 0], coords[i + 1 :, 1]
            )
            distances[i, i + 1 :] = row
            distances[i + 1 :, i] = row
    return distances


@dataclass(frozen=True)
class VariogramParams:
    nugget: float
    sill: float
    range_km: float

    def semivariance(self, distance_km: np.ndarray | float) -> np.ndarray | float:
        distances = np.asarray(distance_km, dtype=float)
        values = self.nugget + self.sill * (1.0 - np.exp(-distances / max(self.range_km, 1e-6)))
        return np.where(distances <= 0.0, 0.0, values)


_NUGGET_FRACTIONS = (0.0, 0.05, 0.15)
_SILL_FRACTIONS = (0.6, 0.9, 1.2, 1.5)
_RANGE_GRID_KM = (3.0, 6.0, 12.0, 24.0, 50.0)
_LENGTH_GRID_KM = (3.0, 6.0, 12.0, 25.0, 50.0)
_NOISE_FRACTIONS = (0.02, 0.05, 0.15, 0.3)


class OrdinaryKriging:
    """Ordinary Kriging with an exponential variogram fitted to station pairs."""

    def __init__(self) -> None:
        self.coords: np.ndarray = np.zeros((0, 2))
        self.values: np.ndarray = np.zeros(0)
        self.variogram = VariogramParams(nugget=0.0, sill=1.0, range_km=10.0)
        self._gamma: np.ndarray = np.zeros((0, 0))

    def fit(self, coords: np.ndarray, values: np.ndarray) -> OrdinaryKriging:
        coords = np.asarray(coords, dtype=float)
        values = np.asarray(values, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) != len(values):
            raise ValueError("coords must be (n, 2) and values must be (n,)")
        if len(values) == 0:
            raise ValueError("OrdinaryKriging needs at least one station")
        self.coords = coords
        self.values = values
        distances = _pairwise_distances(coords)
        if len(values) == 1:
            variance = float(np.var(values)) if np.var(values) > 0 else 100.0
            self.variogram = VariogramParams(nugget=0.0, sill=variance, range_km=10.0)
            self._gamma = np.zeros((1, 1))
            return self

        upper = np.triu_indices(len(values), k=1)
        pair_distances = distances[upper]
        pair_semivariance = 0.5 * (values[upper[0]] - values[upper[1]]) ** 2
        scale = max(float(np.var(values)), 1.0)
        best_sse = np.inf
        best = VariogramParams(nugget=0.0, sill=scale, range_km=12.0)
        for nugget_fraction in _NUGGET_FRACTIONS:
            nugget = nugget_fraction * scale
            for sill_fraction in _SILL_FRACTIONS:
                sill = sill_fraction * scale
                for range_km in _RANGE_GRID_KM:
                    model = nugget + sill * (1.0 - np.exp(-pair_distances / range_km))
                    sse = float(np.sum((pair_semivariance - model) ** 2))
                    if sse < best_sse:
                        best_sse = sse
                        best = VariogramParams(nugget=nugget, sill=sill, range_km=range_km)
        self.variogram = best
        self._gamma = np.asarray(best.semivariance(distances), dtype=float)
        return self

    def predict(self, lat: float, lon: float) -> tuple[float, float]:
        """Return (mean, kriging variance) at a location."""
        count = len(self.values)
        if count == 1:
            return max(0.0, float(self.values[0])), float(self.variogram.sill)
        gamma0 = np.asarray(
            self.variogram.semivariance(
                haversine_km(lat, lon, self.coords[:, 0], self.coords[:, 1])
            ),
            dtype=float,
        )
        matrix = np.ones((count + 1, count + 1), dtype=float)
        matrix[:count, :count] = self._gamma + np.eye(count) * 1e-8
        matrix[count, count] = 0.0
        rhs = np.concatenate([gamma0, [1.0]])
        try:
            solution = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        weights = solution[:count]
        lagrange = solution[count]
        mean = float(np.dot(weights, self.values))
        variance = float(np.dot(weights, gamma0) + lagrange)
        return max(0.0, mean), max(0.0, variance)


class GaussianProcess:
    """Zero-noise RBF Gaussian Process with hyperparameters from marginal likelihood."""

    def __init__(self) -> None:
        self.coords: np.ndarray = np.zeros((0, 2))
        self.values: np.ndarray = np.zeros(0)
        self.length_scale_km: float = 12.0
        self.signal_var: float = 1.0
        self.noise_var: float = 0.05
        self.mean_value: float = 0.0
        self._cholesky: np.ndarray = np.zeros((0, 0))
        self._alpha: np.ndarray = np.zeros(0)

    @staticmethod
    def _kernel(distances: np.ndarray, length_scale: float) -> np.ndarray:
        return np.exp(-0.5 * (distances / max(length_scale, 1e-6)) ** 2)

    def fit(self, coords: np.ndarray, values: np.ndarray) -> GaussianProcess:
        coords = np.asarray(coords, dtype=float)
        values = np.asarray(values, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) != len(values):
            raise ValueError("coords must be (n, 2) and values must be (n,)")
        if len(values) == 0:
            raise ValueError("GaussianProcess needs at least one station")
        self.coords = coords
        self.values = values
        self.mean_value = float(np.mean(values))
        if len(values) == 1:
            self.signal_var = max(float(np.var(values)), 100.0)
            self.noise_var = 0.05 * self.signal_var
            self._cholesky = np.array([[np.sqrt(self.signal_var + self.noise_var)]])
            self._alpha = np.zeros(1)
            return self

        centered = values - self.mean_value
        distances = _pairwise_distances(coords)
        signal = max(float(np.var(values)), 1.0)
        best_lml = -np.inf
        best_length = 12.0
        best_noise = 0.05
        count = len(values)
        for length_scale in _LENGTH_GRID_KM:
            base = signal * self._kernel(distances, length_scale)
            for noise_fraction in _NOISE_FRACTIONS:
                noise = max(noise_fraction * signal, 1e-6)
                covariance = base + np.eye(count) * (noise + 1e-6)
                try:
                    cholesky = np.linalg.cholesky(covariance)
                except np.linalg.LinAlgError:
                    continue
                alpha = np.linalg.solve(
                    cholesky.T, np.linalg.solve(cholesky, centered)
                )
                lml = (
                    -0.5 * float(np.dot(centered, alpha))
                    - float(np.sum(np.log(np.diag(cholesky))))
                    - 0.5 * count * np.log(2.0 * np.pi)
                )
                if lml > best_lml:
                    best_lml = lml
                    best_length = length_scale
                    best_noise = noise
        self.length_scale_km = best_length
        self.signal_var = signal
        self.noise_var = best_noise
        covariance = (
            signal * self._kernel(distances, best_length)
            + np.eye(count) * (best_noise + 1e-6)
        )
        self._cholesky = np.linalg.cholesky(covariance)
        self._alpha = np.linalg.solve(
            self._cholesky.T, np.linalg.solve(self._cholesky, centered)
        )
        return self

    def predict(self, lat: float, lon: float) -> tuple[float, float]:
        """Return (mean, latent variance) at a location."""
        count = len(self.values)
        if count == 1:
            return max(0.0, float(self.values[0])), float(self.signal_var)
        distances = haversine_km(lat, lon, self.coords[:, 0], self.coords[:, 1])
        cross = self.signal_var * self._kernel(np.asarray(distances, dtype=float),
                                               self.length_scale_km)
        mean = self.mean_value + float(np.dot(cross, self._alpha))
        projected = np.linalg.solve(self._cholesky, cross)
        variance = float(self.signal_var - np.dot(projected, projected))
        return max(0.0, mean), max(0.0, variance)
