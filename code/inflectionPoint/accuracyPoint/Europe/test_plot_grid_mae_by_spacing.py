#!/usr/bin/env python3
"""Tests for selected station-spacing grid-MAE map utilities."""
from __future__ import annotations

import unittest

import numpy as np

from plot_grid_mae_by_spacing import (
    SELECTED_DENSITY_INDICES,
    common_color_limits,
    validate_selected_indices,
)


class GridMaeBySpacingTests(unittest.TestCase):
    def test_confirmed_selection_is_valid(self):
        validate_selected_indices(SELECTED_DENSITY_INDICES, 44)

    def test_163km_level_is_not_part_of_scale_defining_selection(self):
        self.assertEqual(len(SELECTED_DENSITY_INDICES), 10)
        self.assertNotIn(16, SELECTED_DENSITY_INDICES)

    def test_selection_must_include_endpoints(self):
        with self.assertRaisesRegex(ValueError, "lowest and highest"):
            validate_selected_indices((2, 6, 11, 15, 20, 25, 30, 34, 39, 43), 44)

    def test_selection_requires_ten_sorted_unique_levels(self):
        with self.assertRaisesRegex(ValueError, "Exactly ten unique"):
            validate_selected_indices((1, 6, 11, 15, 20, 25, 30, 34, 39, 39), 44)
        with self.assertRaisesRegex(ValueError, "ascending"):
            validate_selected_indices((1, 11, 6, 15, 20, 25, 30, 34, 39, 44), 44)

    def test_common_color_limits_exclude_non_land_and_nonfinite_values(self):
        values = np.array([
            [[1.0, 100.0], [np.nan, 2.0]],
            [[3.0, 200.0], [np.nan, 4.0]],
        ])
        land = np.array([[True, False], [True, True]])
        np.testing.assert_allclose(
            common_color_limits(values, land, (1, 2)),
            np.quantile(np.array([1.0, 2.0, 3.0, 4.0]), [0.01, 0.99]),
        )


if __name__ == "__main__":
    unittest.main()
