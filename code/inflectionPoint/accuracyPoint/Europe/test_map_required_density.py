#!/usr/bin/env python3
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr
from matplotlib import colormaps
from matplotlib.colors import TwoSlopeNorm, to_rgba

import map_required_density as module


class RequiredDensityTests(unittest.TestCase):
    def test_decreasing_isotonic_pools_upward_violation(self):
        fitted = module.decreasing_isotonic(np.array([8.0, 7.0, 7.8, 5.0]))
        np.testing.assert_allclose(fitted, [8.0, 7.4, 7.4, 5.0])
        self.assertTrue(np.all(np.diff(fitted) <= 0))

    def test_log_density_interpolation(self):
        densities = np.array([0.1, 1.0, 10.0])
        curves = np.array([8.0, 6.0, 4.0])[:, None, None]
        result = module.required_density(densities, curves, target_mae=5.0)
        self.assertAlmostEqual(float(result["required_density"][0, 0]), np.sqrt(10.0), places=12)
        self.assertEqual(int(result["crossing_density_index"][0, 0]), 3)

    def test_repeat_mean_then_nonmonotonic_isotonic(self):
        densities = np.array([0.1, 1.0, 10.0])
        repeats = np.array([[8.0, 6.0, 5.0], [8.2, 6.2, 4.8], [7.8, 12.8, 5.2]])
        mean_curve = repeats.mean(axis=0)
        result = module.required_density(densities, mean_curve[:, None], 6.0)
        fitted = result["fitted_mae"][:, 0]
        self.assertTrue(np.all(np.diff(fitted) <= 0))
        np.testing.assert_allclose(fitted[:2], [49.0 / 6.0, 49.0 / 6.0])

    def test_minimum_and_unreachable_classification(self):
        densities = np.array([0.1, 1.0, 10.0])
        curves = np.array([[4.0, 9.0], [3.0, 8.0], [2.0, 7.0]])
        result = module.required_density(densities, curves, 5.0)
        self.assertEqual(float(result["required_density"][0]), 0.1)
        self.assertEqual(int(result["minimum_density_reached"][0]), 1)
        self.assertEqual(float(result["required_density"][1]), 10.0)
        self.assertEqual(int(result["unreachable"][1]), 1)
        self.assertEqual(int(result["crossing_density_index"][1]), 0)

    def test_invalid_curve_remains_nan(self):
        result = module.required_density(np.array([0.1, 1.0]), np.array([[8.0, np.nan], [4.0, 3.0]]), 5.0)
        self.assertTrue(np.isnan(result["required_density"][1]))
        self.assertEqual(int(result["unreachable"][1]), 0)

    def test_weighted_quantile(self):
        actual = module.weighted_quantile(np.array([1.0, 2.0, 10.0]), np.array([10.0, 1.0, 1.0]), [0.5])
        self.assertLess(float(actual[0]), 2.0)

    def test_color_center_is_exact(self):
        center = 0.3121082029847866
        norm = TwoSlopeNorm(vmin=np.log10(0.025), vcenter=np.log10(center), vmax=np.log10(28.0))
        self.assertAlmostEqual(float(norm(np.log10(center))), 0.5, places=15)

    def test_reachable_colors_run_green_to_red_and_exclude_unreachable_color(self):
        cmap = colormaps["RdYlGn_r"]
        low, high = np.asarray(cmap(0.0)), np.asarray(cmap(1.0))
        self.assertGreater(low[1], low[0])
        self.assertGreater(high[0], high[1])
        unreachable = np.asarray(to_rgba("#5a0000"))
        samples = np.asarray(cmap(np.linspace(0.0, 1.0, 1024)))
        self.assertFalse(np.any(np.all(np.isclose(samples, unreachable, atol=1e-12), axis=1)))

    def test_atomic_netcdf_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "small.nc"
            ds = xr.Dataset(
                {"required_site_density": (("lat", "lon"), np.array([[0.3, np.nan]], dtype=np.float32)),
                 "unreachable": (("lat", "lon"), np.array([[0, 1]], dtype=np.uint8))},
                coords={"lat": [50.05], "lon": [10.05, 10.15]},
            )
            module.atomic_netcdf(ds, path)
            self.assertTrue(path.is_file())
            self.assertFalse(path.with_suffix(".nc.tmp").exists())
            with xr.open_dataset(path) as loaded:
                self.assertEqual(loaded.required_site_density.shape, (1, 2))
                self.assertEqual(loaded.unreachable.dtype, np.dtype("uint8"))

    def test_results_report_uses_supplied_density_level_count(self):
        summary = {
            "density_levels": list(range(1, 45)), "target_mae": 6.050711616686656,
            "breakpoint_density": 0.3121082029847866,
            "minimum_tested_density": 0.025271919270023206,
            "maximum_tested_density": 138.78706265114994,
            "cells": {"europe_land": 1, "valid": 1, "invalid": 0,
                      "minimum_density_already_reaches_target": 0,
                      "reachable_within_tested_range": 1, "unreachable_within_tested_range": 0,
                      "minimum_density_fraction_of_valid": 0.0,
                      "reachable_fraction_of_valid": 1.0, "unreachable_fraction_of_valid": 0.0},
            "reachable_density_quantiles": {str(q): 1.0 for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
            "reachable_density_area_weighted_quantiles": {str(q): 1.0 for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        }
        with tempfile.TemporaryDirectory() as folder, patch.object(module, "RESULTS_PATH", Path(folder) / "RESULTS.md"):
            module.write_results(summary)
            report = (Path(folder) / "RESULTS.md").read_text(encoding="utf-8")
        self.assertIn("对44档", report)
        self.assertIn("44档×3重复", report)


if __name__ == "__main__":
    unittest.main()