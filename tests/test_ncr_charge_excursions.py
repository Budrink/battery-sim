import unittest
import numpy as np
from scripts.battery_models.ncr_charge_excursions import progress_midpoints, exposure


class ChargeExcursionTests(unittest.TestCase):
    def test_causal_progress_reset_and_cross_file_carry(self):
        q=np.array([.1,.2,.2,.3,.5]);current=np.array([1.,1.,-1.,1.,1.])
        mid,carry=progress_midpoints(q,current)
        np.testing.assert_allclose(mid,[.05,.15,0.,.05,.2],atol=1e-15)
        self.assertAlmostEqual(carry,.3)
        first,carry1=progress_midpoints(q[:2],current[:2])
        second,carry2=progress_midpoints(q[2:]-.2,current[2:],carry1)
        np.testing.assert_allclose(np.r_[first,second],mid,atol=1e-15)
        self.assertAlmostEqual(carry,carry2)
        prefix,_=progress_midpoints(q[:4],current[:4]);np.testing.assert_array_equal(prefix,mid[:4])

    def test_rest_does_not_reset_excursion_and_roundoff_charge_is_kept(self):
        mid,carry=progress_midpoints([0.,.1],[0.,1.],carry=.2)
        self.assertAlmostEqual(mid[1],.25);self.assertAlmostEqual(carry,.3)
        mid,carry=progress_midpoints([1e-9],[-1.])
        self.assertEqual(mid[0],.5e-9);self.assertEqual(carry,0.)
        with self.assertRaises(ValueError):progress_midpoints([.2,.1],[1.,1.])

    def test_joint_constant_forcing_matches_analytic_power_law(self):
        joint=dict(row=np.array([0,1,1]),weight=np.array([.1,.2,.3]),mean=np.array([[.2,np.log(.025),.02],[.3,np.log(.8),.01],[.3,np.log(.8),.01]]),covariance=np.zeros((3,6)))
        c=np.array([5.,.5,20.]);actual=exposure(joint,c,2)
        expected=np.array([.1*np.exp(1+.4)*.025**.5,.5*np.exp(1.5+.2)*.8**.5])
        np.testing.assert_allclose(actual,expected,rtol=2e-15)
        np.testing.assert_allclose(exposure(joint,[0,0,0],2),[.1,.5])

    def test_current_dimension_has_finite_zero_current_and_preserves_charge(self):
        rates=np.array([0.,.05,.5,1.5]);current_coordinate=np.log((1+rates)/1.5)
        joint=dict(row=np.arange(4),weight=np.full(4,.1),mean=np.c_[np.zeros((4,3)),current_coordinate],covariance=np.zeros((4,10)))
        np.testing.assert_allclose(exposure(joint,[0,0,0],4),.1)
        np.testing.assert_allclose(exposure(joint,[0,0,0,-2],4),.1*((1+rates)/1.5)**-2)
        self.assertTrue(np.isfinite(exposure(joint,[0,0,0,-10],4)).all())
        legacy=dict(row=np.array([0]),weight=np.array([1.]),mean=np.zeros((1,3)),covariance=np.zeros((1,6)))
        with self.assertRaises(ValueError):exposure(legacy,[0,0,0,1],1)
