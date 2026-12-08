#!/usr/bin/env python3
"""Fast unit checks for split, lag-related dates, streaming metrics and NTL filling."""
from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import xarray as xr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from build_samples import create_splits, stratified_indices
from evaluate_and_plot import StreamingMetrics
from preprocess_remote_sensing import load_nearest_ntl, parse_cache_date


class PipelineTests(unittest.TestCase):
    def test_date_splits_are_disjoint_and_lag_safe(self):
        splits = create_splits(123)
        sets = {name: set(days) for name, days in splits.items()}
        self.assertFalse(sets["train"] & sets["valid"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["valid"] & sets["test"])
        self.assertEqual(min(set.union(*sets.values())), date(2023, 1, 3))
        self.assertEqual(sum(map(len, sets.values())), 729)

    def test_streaming_metrics_match_sklearn(self):
        y = np.array([1.0, 2.0, 4.0, 8.0, 9.0])
        p = np.array([1.2, 1.8, 3.5, 8.5, 8.8])
        stream = StreamingMetrics(); stream.update(y[:2], p[:2]); stream.update(y[2:], p[2:])
        got = stream.result()
        self.assertAlmostEqual(got["R2"], r2_score(y, p))
        self.assertAlmostEqual(got["RMSE"], np.sqrt(mean_squared_error(y, p)))
        self.assertAlmostEqual(got["MAE"], mean_absolute_error(y, p))
        self.assertAlmostEqual(got["Pearson_r"], np.corrcoef(y, p)[0, 1])

    def test_spatial_stratification(self):
        valid = np.ones(16 * 16, dtype=bool)
        selected = stratified_indices(valid, 16, 16, 40, np.random.default_rng(7), block_size=4)
        self.assertEqual(selected.size, 40)
        self.assertEqual(np.unique(selected).size, 40)

    def test_nearest_ntl_is_per_cell_and_prefers_past_tie(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); lat = [0, 1]; lon = [0, 1]
            values = {
                date(2023, 1, 9): np.array([[1, np.nan], [1, 1]], dtype=np.float32),
                date(2023, 1, 11): np.array([[2, 2], [2, 2]], dtype=np.float32),
            }
            sources = {}
            for day, field in values.items():
                path = root / f"ntl_{day:%Y_%m_%d}.nc"
                xr.Dataset({"VIIRS_NTL": (("lat", "lon"), field)}, coords={"lat": lat, "lon": lon}).to_netcdf(path)
                sources[day] = path
            result, distance, source_day = load_nearest_ntl(date(2023, 1, 10), sources, np.ones((2, 2), bool), 1)
            np.testing.assert_array_equal(result, [[1, 2], [1, 1]])
            np.testing.assert_array_equal(distance, np.ones((2, 2)))
            self.assertEqual(source_day[0, 0], (date(2023, 1, 9) - date(1970, 1, 1)).days)
            self.assertEqual(source_day[0, 1], (date(2023, 1, 11) - date(1970, 1, 1)).days)

    def test_cache_date_parser(self):
        self.assertEqual(parse_cache_date(Path("ntl_2024_02_29.nc")), date(2024, 2, 29))


if __name__ == "__main__":
    unittest.main()
