#!/usr/bin/env python3
"""Lazy access to cached daily feature grids, including leakage-safe lags."""
from __future__ import annotations

from collections import OrderedDict
from datetime import date, timedelta

import numpy as np
import xarray as xr

from config import (
    BASE_DYNAMIC_FEATURES, FEATURES, LAG_FEATURES, LAG_SOURCES,
    STATIC_FEATURES, TARGET_NAME, month_cache, slow_cache,
)


class FeatureStore:
    def __init__(self, max_open_months: int = 4):
        static_path = month_cache(2023, 1).parents[1] / "static_features.nc"
        if not static_path.is_file():
            raise FileNotFoundError(f"Static cache not found: {static_path}")
        self.static = xr.open_dataset(static_path)
        self.slow = {year: xr.open_dataset(slow_cache(year)) for year in (2023, 2024)}
        self.months: OrderedDict[tuple[int, int], xr.Dataset] = OrderedDict()
        self.max_open_months = max_open_months
        self.lat = np.asarray(self.static.lat.values)
        self.lon = np.asarray(self.static.lon.values)

    def close(self):
        self.static.close()
        for ds in self.slow.values():
            ds.close()
        for ds in self.months.values():
            ds.close()
        self.months.clear()

    def _month(self, day: date) -> xr.Dataset:
        key = (day.year, day.month)
        if key not in self.months:
            path = month_cache(*key)
            if not path.is_file():
                raise FileNotFoundError(f"Dynamic cache not found: {path}")
            self.months[key] = xr.open_dataset(path)
            while len(self.months) > self.max_open_months:
                _, old = self.months.popitem(last=False)
                old.close()
        self.months.move_to_end(key)
        return self.months[key]

    @staticmethod
    def _time(day: date) -> np.datetime64:
        return np.datetime64(f"{day.isoformat()}T13:00:00", "ns")

    def dynamic(self, day: date, name: str) -> np.ndarray:
        ds = self._month(day)
        return np.asarray(ds[name].sel(time=self._time(day)).values, dtype=np.float32)

    def feature_grids(self, day: date) -> tuple[list[np.ndarray], np.ndarray]:
        current = self._month(day)
        timestamp = self._time(day)
        grids: dict[str, np.ndarray] = {}
        for name in current.data_vars:
            if name != TARGET_NAME:
                grids[name] = np.asarray(current[name].sel(time=timestamp).values, dtype=np.float32)
        for name in STATIC_FEATURES:
            grids[name] = np.asarray(self.static[name].values, dtype=np.float32)
        population_name = f"Population_{day.year}"
        grids["Population"] = np.asarray(self.static[population_name].values, dtype=np.float32)
        slow = self.slow[day.year]
        for name in ("MODIS_NDVI", "VIIRS_NTL"):
            grids[name] = np.asarray(slow[name].sel(time=timestamp).values, dtype=np.float32)
        doy = day.timetuple().tm_yday
        angle = 2.0 * np.pi * doy / 365.2425
        shape = (self.lat.size, self.lon.size)
        grids["doy"] = np.full(shape, doy, dtype=np.float32)
        grids["sin_doy"] = np.full(shape, np.sin(angle), dtype=np.float32)
        grids["cos_doy"] = np.full(shape, np.cos(angle), dtype=np.float32)
        for lag_name, (source, lag_days) in LAG_SOURCES.items():
            grids[lag_name] = self.dynamic(day - timedelta(days=lag_days), source)
        missing = [name for name in FEATURES if name not in grids]
        if missing:
            raise KeyError(f"Missing model features for {day}: {missing}")
        target = np.asarray(current[TARGET_NAME].sel(time=timestamp).values, dtype=np.float32)
        return [grids[name] for name in FEATURES], target

    def matrix(self, day: date) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        grids, target = self.feature_grids(day)
        matrix = np.column_stack([grid.ravel() for grid in grids]).astype(np.float32, copy=False)
        target_flat = target.ravel()
        required_names = BASE_DYNAMIC_FEATURES + LAG_FEATURES
        required_columns = [FEATURES.index(name) for name in required_names]
        # XGBoost handles NaN natively for optional static/remote predictors.
        # Require only target plus leakage-safe core dynamic predictors and
        # lags, allowing full-grid inference where land-cover is unavailable
        # over ocean cells.
        valid = np.isfinite(target_flat) & np.isfinite(matrix[:, required_columns]).all(axis=1)
        return matrix, target_flat, valid

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
