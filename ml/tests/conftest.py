"""Shared pytest fixtures for Member B tests."""

from __future__ import annotations

import pytest

from airwindow_ml.config import CityConfig
from airwindow_ml.synthetic import SyntheticDataset, generate_synthetic_dataset


@pytest.fixture(scope="session")
def city() -> CityConfig:
    return CityConfig.load()


@pytest.fixture(scope="session")
def small_dataset(city: CityConfig) -> SyntheticDataset:
    """Four-day synthetic slice used by estimator and contract tests."""
    return generate_synthetic_dataset(city, "2026-11-20", "2026-11-24", seed=7)


@pytest.fixture(scope="session")
def full_dataset(city: CityConfig) -> SyntheticDataset:
    """Full October-to-December synthetic pilot dataset (seed from city config)."""
    return generate_synthetic_dataset(city, "2026-10-01", "2026-12-18", seed=city.seed)
