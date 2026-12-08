#!/usr/bin/env python3
"""Tests for continuous segmented accuracy-breakpoint analysis."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze_accuracy_inflection import (
    DEFAULT_INPUT,
    read_input,
    run_bootstrap,
    search_breakpoint,
    segmented_design,
)


class SegmentedRegressionTests(unittest.TestCase):
    def synthetic(self):
        density_index = np.arange(1, 41)
        site_count = np.arange(20, 60)
        density = np.geomspace(0.02, 30.0, 40)
        x = np.log10(density)
        c_pos = 19
        c = x[c_pos]
        beta = np.array([5.5, -0.8, -0.08])
        y = segmented_design(x, c) @ beta
        return x, y, density_index, site_count, density, c_pos, beta

    def test_exact_known_breakpoint_is_recovered(self):
        x, y, indices, sites, density, c_pos, beta = self.synthetic()
        best, candidates = search_breakpoint(x, y, indices, sites, density)
        self.assertEqual(best.density_index, c_pos + 1)
        self.assertAlmostEqual(best.sse, 0.0, places=25)
        self.assertAlmostEqual(best.slope_before, beta[1], places=12)
        self.assertAlmostEqual(best.slope_after, beta[2], places=12)
        self.assertAlmostEqual(best.slope_growth_factor, 10.0, places=10)
        self.assertEqual(len(candidates), 31)

    def test_fit_is_continuous_at_breakpoint(self):
        x, y, indices, sites, density, _, _ = self.synthetic()
        best, _ = search_breakpoint(x, y, indices, sites, density)
        c = best.log10_density
        eps = 1e-9
        left = best.intercept + best.slope_before * (c - eps)
        right = best.intercept + best.slope_before * c + best.slope_after * eps
        self.assertAlmostEqual(left, right, places=8)

    def test_invalid_candidate_range_is_rejected(self):
        x, y, indices, sites, density, _, _ = self.synthetic()
        with self.assertRaises(ValueError):
            search_breakpoint(x, y, indices, sites, density, first=0, last=35)
        with self.assertRaises(ValueError):
            search_breakpoint(x, y, indices, sites, density, first=20, last=41)


class InputAndBootstrapTests(unittest.TestCase):
    def test_real_full_input_contract(self):
        data = read_input(DEFAULT_INPUT)
        self.assertEqual(data["mae"].shape, (44, 3))
        self.assertTrue(np.all(np.diff(data["density"]) > 0))
        self.assertTrue(np.all(np.diff(data["spacing"]) < 0))
        best, candidates = search_breakpoint(
            data["log_density"], data["mean"], data["density_index"],
            data["site_count"], data["density"],
        )
        self.assertGreaterEqual(best.density_index, 5)
        self.assertLessEqual(best.density_index, 35)
        self.assertEqual(len(candidates), 31)

    def test_bootstrap_is_reproducible(self):
        data = read_input(DEFAULT_INPUT)
        first = run_bootstrap(data, 8, 12345)
        second = run_bootstrap(data, 8, 12345)
        self.assertEqual(first, second)

    def test_missing_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["density_index"])
                writer.writeheader()
                writer.writerow({"density_index": 1})
            with self.assertRaisesRegex(ValueError, "missing columns"):
                read_input(path)

    def test_wrong_row_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.csv"
            fieldnames = [
                "density_index", "site_count", "sites_per_10000_km2", "nn_mean_km", "n_repeats",
                "MAE_mean", "MAE_sd", "MAE_repeat_1", "MAE_repeat_2", "MAE_repeat_3",
            ]
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(dict.fromkeys(fieldnames, 1))
            with self.assertRaisesRegex(ValueError, "at least"):
                read_input(path)


if __name__ == "__main__":
    unittest.main()
