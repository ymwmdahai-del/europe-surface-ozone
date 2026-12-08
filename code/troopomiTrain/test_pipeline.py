#!/usr/bin/env python3
from __future__ import annotations
import unittest
import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from config import FEATURES
from common import StreamingMetrics,chord_to_km,unit_sphere
from evaluate_and_plot import sample_scatter
class Tests(unittest.TestCase):
    def test_feature_count(self):self.assertEqual(len(FEATURES),33);self.assertTrue(all("CAMS_tc" not in x for x in FEATURES))
    def test_metrics(self):
        y=np.array([1.,2.,4.,8.]);p=np.array([1.2,1.8,3.5,8.5]);m=StreamingMetrics();m.update(y[:2],p[:2]);m.update(y[2:],p[2:]);r=m.result();self.assertAlmostEqual(r["MAE"],mean_absolute_error(y,p));self.assertAlmostEqual(r["RMSE"],np.sqrt(mean_squared_error(y,p)));self.assertAlmostEqual(r["R2"],r2_score(y,p))
    def test_geodesic(self):self.assertAlmostEqual(float(chord_to_km(np.linalg.norm(unit_sphere([0],[0])-unit_sphere([0],[1]),axis=1))[0]),111.195,places=2)
    def test_sample_reproducible(self):
        y=np.arange(1000.);p=y+1;a=sample_scatter(y,p,100,np.random.default_rng(2));b=sample_scatter(y,p,100,np.random.default_rng(2));np.testing.assert_array_equal(a[0],b[0])
if __name__=="__main__":unittest.main()
