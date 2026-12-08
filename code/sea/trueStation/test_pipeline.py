#!/usr/bin/env python3
from __future__ import annotations

import unittest
import numpy as np

from common import StreamingMetrics,read_splits
from map_stations import level_count,map_sites_to_grid,nearest_indices,unique_cells


class Module2Tests(unittest.TestCase):
    def test_splits_disjoint(self):
        s={k:set(v) for k,v in read_splits().items()}; self.assertFalse(s["train"]&s["valid"]); self.assertFalse(s["train"]&s["test"]); self.assertFalse(s["valid"]&s["test"])

    def test_nearest_grid_tie_prefers_lower(self):
        np.testing.assert_array_equal(nearest_indices(np.array([0.,1.,2.]),np.array([.5,1.6,-2,5])),[0,2,0,2])

    def test_duplicate_cells_are_deduplicated(self):
        sites=[{"station_id":"a","latitude":.1,"longitude":.1,"natural_earth_country_a3":"AAA"},{"station_id":"b","latitude":.2,"longitude":.2,"natural_earth_country_a3":"AAA"}]
        mapped=map_sites_to_grid(sites,np.array([0.,1.]),np.array([0.,1.])); unique=unique_cells(mapped); self.assertEqual(len(unique),1); self.assertEqual(unique[0]["station_count"],2)

    def test_adaptation_counts(self):
        self.assertEqual(level_count("0",40),0); self.assertEqual(level_count("5",40),5); self.assertEqual(level_count("50pct",40),20); self.assertEqual(level_count("100pct",40),40)

    def test_metric_definitions_and_calibration(self):
        y=np.array([1.,2.,4.,8.]); p=np.array([1.2,1.8,3.5,8.5]); m=StreamingMetrics(); m.update(y[:2],p[:2]); m.update(y[2:],p[2:]); r=m.result()
        mse=np.mean((p-y)**2); r2=1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)
        self.assertAlmostEqual(r["MAE"],np.mean(np.abs(p-y))); self.assertAlmostEqual(r["RMSE"],np.sqrt(mse)); self.assertAlmostEqual(r["R2"],r2); self.assertAlmostEqual(r["bias"],np.mean(p-y)); self.assertAlmostEqual(r["MSE"],mse); self.assertAlmostEqual(r["Pearson_r"],np.corrcoef(y,p)[0,1])


if __name__=="__main__":unittest.main()
