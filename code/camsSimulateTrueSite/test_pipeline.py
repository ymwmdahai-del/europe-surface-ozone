#!/usr/bin/env python3
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common import StreamingMetrics, read_splits
from evaluate_and_plot import masked_temporal_mae, spatial_attainment, stratified_plot_sample
from map_real_sites import map_sites_to_grid, nearest_indices


class PipelineTests(unittest.TestCase):
    def test_splits_disjoint(self):
        splits = {k: set(v) for k, v in read_splits().items()}; self.assertFalse(splits["train"] & splits["valid"]); self.assertFalse(splits["train"] & splits["test"]); self.assertFalse(splits["valid"] & splits["test"])

    def test_nearest_grid_tie_prefers_lower(self):
        np.testing.assert_array_equal(nearest_indices(np.array([0., 1., 2.]), np.array([.5, 1.6, -2, 5])), [0, 2, 0, 2])

    def test_duplicate_cells_are_deduplicated(self):
        sites = [{"station_id": "a", "latitude": .1, "longitude": .1, "natural_earth_country_a3": "AAA"}, {"station_id": "b", "latitude": .2, "longitude": .2, "natural_earth_country_a3": "AAA"}]
        mapped, unique = map_sites_to_grid(sites, np.array([0., 1.]), np.array([0., 1.])); self.assertEqual(len(mapped), 2); self.assertEqual(len(unique), 1); self.assertEqual(unique[0]["station_count"], 2)

    def test_streaming_metrics(self):
        y = np.array([1., 2., 4., 8.]); p = np.array([1.2, 1.8, 3.5, 8.5]); stream = StreamingMetrics(); stream.update(y[:2], p[:2]); stream.update(y[2:], p[2:]); result = stream.result()
        self.assertAlmostEqual(result["R2"], r2_score(y, p)); self.assertAlmostEqual(result["RMSE"], np.sqrt(mean_squared_error(y, p))); self.assertAlmostEqual(result["MAE"], mean_absolute_error(y, p)); self.assertAlmostEqual(result["Pearson_r"], np.corrcoef(y, p)[0, 1])

    def test_spatial_attainment_nested_and_denominator(self):
        mae = np.array([[1., 7.], [11., np.nan]]); valid = np.array([[1, 1], [1, 1]], bool); result = spatial_attainment(mae, valid)
        self.assertEqual(result["denominator_cells"], 3); self.assertEqual(result["mae_le_5"]["cells"], 1); self.assertEqual(result["mae_le_10"]["cells"], 2)

    def test_plot_sample_reproducible(self):
        y = np.linspace(0, 100, 1000); p = y + 1
        a = stratified_plot_sample(y, p, 100, np.random.default_rng(3)); b = stratified_plot_sample(y, p, 100, np.random.default_rng(3)); np.testing.assert_array_equal(a[0], b[0])

    def test_temporal_mae_map_masks_non_land_and_zero_day_cells(self):
        mae = np.array([[1., 2.], [3., 4.]])
        land = np.array([[1, 1], [0, 1]], dtype=bool)
        days = np.array([[2, 0], [2, 1]])
        result = masked_temporal_mae(mae, land, days)
        self.assertEqual(result[0, 0], 1.0)
        self.assertTrue(np.isnan(result[0, 1]))
        self.assertTrue(np.isnan(result[1, 0]))
        self.assertEqual(result[1, 1], 4.0)


if __name__ == "__main__": unittest.main()
