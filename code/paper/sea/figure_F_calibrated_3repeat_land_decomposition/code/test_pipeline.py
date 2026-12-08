#!/usr/bin/env python3
import unittest
import numpy as np
from config import DISTANCE_EDGES_KM,N_LEVELS,N_REPEATS
from generate_networks import balanced_nested_sequence,calibration_counts
from evaluate_bias import distances_to_sites

class Tests(unittest.TestCase):
    def test_calibration_candidates(self):
        x=calibration_counts(104546);self.assertGreaterEqual(len(x),N_LEVELS);self.assertTrue(np.all(np.diff(x)>0));self.assertEqual(x[0],1);self.assertLess(x[-1],104546)
    def test_distance_bins_and_repeats(self):
        self.assertEqual(N_LEVELS,11);self.assertEqual(N_REPEATS,3);self.assertEqual(DISTANCE_EDGES_KM[-2:],(1500,2500));self.assertEqual((DISTANCE_EDGES_KM[-2]+DISTANCE_EDGES_KM[-1])/2,2000)
    def test_network_reproducible_unique(self):
        lat=np.linspace(40,50,100);lon=np.linspace(-5,5,100);a=balanced_nested_sequence(lat,lon,30,7);b=balanced_nested_sequence(lat,lon,30,7);self.assertTrue(np.array_equal(a,b));self.assertEqual(len(np.unique(a)),30)
    def test_distance_zero_at_site(self):
        lat=np.array([0.,1.]);lon=np.array([0.,1.]);d=distances_to_sites(lat,lon,np.array([0]));self.assertAlmostEqual(float(d[0]),0.,places=5);self.assertGreater(float(d[-1]),100.)
if __name__=="__main__":unittest.main()
