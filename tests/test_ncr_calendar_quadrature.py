import unittest
import numpy as np
from scripts.battery_models.ncr_calendar_quadrature import segments


class CalendarQuadratureTests(unittest.TestCase):
    def test_right_endpoint_boundary_and_exact_duration_splitting(self):
        row,weight,features=segments([0.,2.,5.],[3.,4.,2.5],[20.,30.,40.],np.array([0.,1.,3.,5.]),.5)
        np.testing.assert_array_equal(row,[0,1,1,2])
        np.testing.assert_allclose(weight,[.5,1.,1.,2.])
        np.testing.assert_allclose(features[:,0],[.3,.3,-1.2,-1.2])
        np.testing.assert_allclose(np.bincount(row,weights=weight),[.5,2.,2.])
        beta=8.;theta=20.
        actual=np.sum(weight*np.exp(features@np.array([beta,theta])))
        expected=1.5*np.exp(beta*.3+theta*(1-298.15/303.15))+3*np.exp(beta*-1.2+theta*(1-298.15/313.15))
        self.assertAlmostEqual(actual,expected,places=12)

    def test_clipping_and_no_exposure_outside_source(self):
        row,weight,features=segments([1.,4.],[4.,4.],[25.,25.],np.array([0.,2.,3.,5.]),2.5)
        np.testing.assert_array_equal(row,[1,2]);np.testing.assert_allclose(weight,[.5,1.])
        self.assertEqual(len(segments([6.,7.],[4.,4.],[25.,25.],np.array([0.,5.]),0.)[0]),0)
        with self.assertRaises(ValueError):segments([1.,.5],[4.,4.],[25.,25.],np.array([0.,5.]),0.)
