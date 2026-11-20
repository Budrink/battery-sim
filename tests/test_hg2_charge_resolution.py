import unittest
import numpy as np

from scripts.battery_models.hg2_charge_resolution import charge_at


class SourceChargePrimitive(unittest.TestCase):
    def test_zero_crossing_at_arbitrary_event_boundaries(self):
        t=np.array([0.,30.,60.]);i=np.array([-2.,2.,2.]);q=np.array([0.,7.5,15.,22.5,30.,45.,60.])
        signed=charge_at(t,i,q)*3600
        positive=charge_at(t,i,q,True)*3600
        np.testing.assert_allclose(signed,[0.,-11.25,-15.,-11.25,0.,30.,60.],atol=1e-12)
        np.testing.assert_allclose(positive,[0.,0.,0.,3.75,15.,45.,75.],atol=1e-12)
        self.assertAlmostEqual((charge_at(t,i,np.array([45.]))-charge_at(t,i,np.array([7.5])))[0]*3600,41.25)

    def test_no_extrapolation_beyond_logged_input(self):
        with self.assertRaises(ValueError):charge_at(np.array([0.,30.]),np.array([1.,1.]),np.array([31.]))


if __name__=='__main__':unittest.main()
