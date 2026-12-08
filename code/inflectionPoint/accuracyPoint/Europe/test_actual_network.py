#!/usr/bin/env python3
from __future__ import annotations

import unittest

import numpy as np

import analyze_actual_network as module


class ActualNetworkTests(unittest.TestCase):
    def test_parse_numeric_strings(self):
        np.testing.assert_allclose(module.parse_numeric(np.array(["1.25", " 2,5 "]), "x"), [1.25, 2.5])
        with self.assertRaises(ValueError):
            module.parse_numeric(np.array(["bad"]), "x")

    def test_haversine_balltree_radius_boundary(self):
        lat = np.array([0.0])
        lon = np.array([0.0, 1.0, 2.0])
        land = np.ones((1, 3), dtype=bool)
        # One degree longitude at the equator is about 111.2 km.
        counts = module.local_station_counts(lat, lon, land, np.array([0.0]), np.array([0.0]), radius_km=100.0)
        np.testing.assert_array_equal(counts, [[1, 0, 0]])

    def test_density_formula(self):
        counts = np.array([0, 1, 3])
        density = counts * 10000.0 / (np.pi * 100.0 ** 2)
        np.testing.assert_allclose(density, counts / np.pi, rtol=0, atol=1e-15)

    def test_classification_boundaries_and_unreachable(self):
        required = np.ones((1, 6))
        actual = np.array([[1.0, 0.8, 0.799, 0.5, 0.499, 100.0]])
        land = np.ones((1, 6), dtype=bool)
        unreachable = np.array([[0, 0, 0, 0, 0, 1]], dtype=bool)
        ratio, status, classes = module.classify_network(actual, required, land, unreachable)
        np.testing.assert_array_equal(status, [[1, 2, 2, 2, 2, 3]])
        np.testing.assert_array_equal(classes, [[1, 2, 3, 3, 4, 5]])
        self.assertTrue(np.isnan(ratio[0, 5]))

    def test_non_land_is_zero_class_and_nan_ratio(self):
        ratio, status, classes = module.classify_network(
            np.array([[1.0, np.nan]]), np.array([[1.0, np.nan]]),
            np.array([[True, False]]), np.array([[False, False]]))
        self.assertEqual(int(status[0, 1]), 0)
        self.assertEqual(int(classes[0, 1]), 0)
        self.assertTrue(np.isnan(ratio[0, 1]))

    def test_unmonitored_country_cells_are_outside_assessment_domain(self):
        assessment_land = np.array([[True, False]], dtype=bool)
        ratio, status, classes = module.classify_network(
            np.array([[1.0, np.nan]]), np.array([[1.0, np.nan]]),
            assessment_land, np.array([[False, False]]))
        self.assertEqual(int(status[0, 0]), 1)
        self.assertEqual(int(classes[0, 0]), 1)
        self.assertEqual(int(status[0, 1]), 0)
        self.assertEqual(int(classes[0, 1]), 0)
        self.assertTrue(np.isnan(ratio[0, 1]))

    def test_country_geometry_assignment(self):
        from shapely.geometry import box
        countries = {"AAA": box(0.0, 0.0, 1.0, 1.0), "BBB": box(1.0, 0.0, 2.0, 1.0)}
        assigned = module.assign_european_countries(np.array([0.5, 1.5, 3.0]), np.array([0.5, 0.5, 0.5]), countries)
        np.testing.assert_array_equal(assigned, ["AAA", "BBB", ""])

    def test_reported_country_prevents_border_station_admitting_wrong_country(self):
        from shapely.geometry import box
        countries = {"EST": box(0.0, 0.0, 1.0, 1.0), "RUS": box(1.0, 0.0, 2.0, 1.0)}
        assigned = module.assign_european_countries(
            np.array([1.5]), np.array([0.5]), countries,
            reported_country_codes=np.array(["EE"]), source_country_codes={"EE": "EST"}
        )
        np.testing.assert_array_equal(assigned, ["EST"])

    def test_missing_land_input_is_rejected(self):
        with self.assertRaises(ValueError):
            module.classify_network(np.array([[np.nan]]), np.array([[1.0]]),
                                    np.array([[True]]), np.array([[False]]))

    def test_category_statistics_cell_and_area_sums(self):
        classes = np.array([[1, 2], [2, 0]], dtype=np.uint8)
        land = classes > 0
        area = np.array([[1.0, 2.0], [3.0, 99.0]])
        rows = module.category_statistics(classes, land, area, {1: "one", 2: "two"})
        self.assertAlmostEqual(sum(row["cell_fraction"] for row in rows), 1.0)
        self.assertAlmostEqual(sum(row["area_fraction"] for row in rows), 1.0)
        self.assertEqual(rows[0]["cells"], 1)
        self.assertAlmostEqual(rows[0]["area_fraction"], 1.0 / 6.0)


if __name__ == "__main__":
    unittest.main()