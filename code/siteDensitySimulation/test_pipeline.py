#!/usr/bin/env python3
"""Fast tests for numerical, design, aggregation and selection invariants."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from common import StreamingMetrics, read_splits, write_json
from generate_networks import (balanced_nested_sequence, nearest_neighbor_stats,
                               station_counts, unique_log_counts)
from land_mask import spherical_cell_areas
from plot_density_mae import aggregate
from plot_representative_maps import select_representatives


class SpacingLevelTests(unittest.TestCase):
    def test_legacy_40_unique_log_counts(self):
        values=unique_log_counts(20,20000,40)
        self.assertEqual(len(values),40); self.assertEqual(len(set(values)),40); self.assertTrue(np.all(np.diff(values)>0)); self.assertEqual(values[0],20); self.assertEqual(values[-1],20000)
    def test_extended_land_station_counts_preserve_legacy_prefix(self):
        counts=station_counts(109835); legacy=unique_log_counts(20,21967,40)
        self.assertEqual(len(counts),44); np.testing.assert_array_equal(counts[:40],legacy)
        np.testing.assert_array_equal(counts[-4:],np.array([43934,65901,87868,109835]))
        self.assertTrue(np.all(np.diff(counts)>0)); self.assertEqual(counts[-1],109835)
    def test_invalid_count_range(self):
        with self.assertRaises(ValueError): unique_log_counts(20,30,40)


class AreaAndNetworkTests(unittest.TestCase):
    def test_global_spherical_area(self):
        area=spherical_cell_areas(np.arange(-89.75,90,.5),np.arange(-179.5,180,1))
        expected=4*np.pi*6371.0088**2
        self.assertAlmostEqual(float(area.sum())/expected,1.0,places=10)
    def test_nested_reproducible_balanced_network(self):
        lat,lon=np.meshgrid(np.linspace(35,65,15),np.linspace(-15,35,20),indexing="ij"); lat,lon=lat.ravel(),lon.ravel()
        a=balanced_nested_sequence(lat,lon,80,123); b=balanced_nested_sequence(lat,lon,80,123)
        np.testing.assert_array_equal(a,b); self.assertEqual(len(np.unique(a)),80); self.assertTrue(set(a[:20]).issubset(a[:50]))
        sparse=nearest_neighbor_stats(lat[a[:20]],lon[a[:20]])["nn_mean_km"]
        dense=nearest_neighbor_stats(lat[a[:80]],lon[a[:80]])["nn_mean_km"]
        self.assertGreater(sparse,dense)
    def test_existing_prefix_is_preserved_when_extending_network(self):
        lat,lon=np.meshgrid(np.linspace(35,65,15),np.linspace(-15,35,20),indexing="ij"); lat,lon=lat.ravel(),lon.ravel()
        prefix=balanced_nested_sequence(lat,lon,40,123)
        extended=balanced_nested_sequence(lat,lon,80,999,prefix)
        np.testing.assert_array_equal(extended[:40],prefix); self.assertEqual(len(np.unique(extended)),80)


class ContractAndMetricTests(unittest.TestCase):
    def test_splits_are_disjoint(self):
        splits=read_splits(); sets=[set(x) for x in splits.values()]
        self.assertFalse(sets[0]&sets[1]); self.assertFalse(sets[0]&sets[2]); self.assertFalse(sets[1]&sets[2])
    def test_streaming_metrics(self):
        y=np.array([1.,2.,4.,8.]); p=np.array([2.,2.,3.,10.]); metric=StreamingMetrics(); metric.update(y[:2],p[:2]); metric.update(y[2:],p[2:]); out=metric.result()
        self.assertAlmostEqual(out["MAE"],np.mean(np.abs(y-p))); self.assertAlmostEqual(out["RMSE"],np.sqrt(np.mean((y-p)**2))); self.assertEqual(out["N"],4)
    def test_atomic_resume_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"complete.json"; write_json(path,{"complete":True}); self.assertIn('"complete": true',path.read_text())


class ResultTests(unittest.TestCase):
    def test_aggregate_mean_and_t_interval(self):
        rows=[{"density_index":1,"repeat":i+1,"MAE":v,"site_count":20,
               "sites_per_10000_km2":0.025,"nn_mean_km":100. + i}
              for i,v in enumerate((1.,2.,3.))]
        out=aggregate(rows)[0]; self.assertEqual(out["MAE_mean"],2.); self.assertEqual(out["nn_mean_km"],101.); self.assertEqual(out["sites_per_10000_km2"],0.025); self.assertEqual(out["MAE_sd"],1.); self.assertLess(out["MAE_ci95_low"],1.); self.assertGreater(out["MAE_ci95_high"],3.)
    def test_representative_closest_to_mean(self):
        rows=[{"density_index":1,"repeat":1,"MAE":1.0},{"density_index":1,"repeat":2,"MAE":2.1},{"density_index":1,"repeat":3,"MAE":5.0}]
        self.assertEqual(select_representatives(rows)[0]["repeat"],2)

if __name__ == "__main__": unittest.main()
