import unittest
import numpy as np
from scripts.battery_models.pf_measured_chamber import chamber_rejection


class ChamberInputTests(unittest.TestCase):
    def test_moving_chamber_is_kept(self):
        self.assertIsNone(chamber_rejection(np.array([0,1]),np.array([1.,23.]),1.))

    def test_missing_and_conflicting_constant_are_not_fitted(self):
        self.assertIsNotNone(chamber_rejection(np.array([0,1]),np.array([np.nan,np.nan]),10.))
        self.assertIsNotNone(chamber_rejection(np.array([0,1]),np.array([0.,0.]),-10.))

    def test_ambiguous_duplicate_is_rejected(self):
        self.assertIsNotNone(chamber_rejection(np.array([0,0]),np.array([1.,2.]),1.))


if __name__=='__main__':unittest.main()
