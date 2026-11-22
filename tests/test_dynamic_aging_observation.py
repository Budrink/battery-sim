import unittest
import numpy as np

from scripts.battery_models.dynamic_aging_observation import Observation


class DynamicAgingObservationTests(unittest.TestCase):
    def test_depletion_transport_uses_remaining_stock_without_changing_capacity(self):
        electrical=dict(cells={'a':dict(capacity_ah=3.3,tau_25_s=20.,r_25_ohm=.05)})
        p=np.zeros(25);p[6]=3.3;p[7]=np.log(20);p[8]=np.log(.05)
        p[9:12]=[3.,2.,4.];p[21]=1.
        state=dict(persistent=np.array([0.,.1,.1]),labile=np.array([0.,.5,.0]))
        observer=Observation(None,electrical,'depletion')
        actual=observer.coordinates(p,{'cell':'a'},state,np.arange(3))
        linear=Observation(None,electrical,'linear').coordinates(p,{'cell':'a'},state,np.arange(3))
        np.testing.assert_array_equal(actual[:,0],linear[:,0])
        np.testing.assert_allclose(actual[0],linear[0],atol=0)
        available=1-state['persistent']-state['labile']
        np.testing.assert_allclose(np.exp(actual[:,1]),20+(np.exp(linear[:,1])-20)/available)
        np.testing.assert_allclose(np.exp(actual[:,2]),.05+(np.exp(linear[:,2])-.05)/available)
        self.assertEqual(actual[1,0],actual[2,0])
        self.assertGreater(actual[1,1]-actual[2,1],linear[1,1]-linear[2,1])
        depleted=dict(persistent=np.array([.5]),labile=np.array([.5]))
        with self.assertRaises(ValueError):observer.coordinates(p,{'cell':'a'},depleted,np.array([0]))

    def test_fresh_boundary_and_no_charge_refund_during_recovery(self):
        electrical=dict(cells={'cell':dict(capacity_ah=3.3,tau_25_s=20.,r_25_ohm=.05)},
                        reference_capacity_ah=3.3,reference_tau_25_s=20.)
        observer=Observation(None,electrical)
        p=np.zeros(25);p[6]=3.3;p[7]=np.log(20);p[8]=np.log(.05)
        p[9:12]=[3.,2.,4.];p[21]=1.
        state=dict(persistent=np.array([0.,.1,.1]),labile=np.array([0.,.2,.0]))
        result=observer.coordinates(p,{'cell':'cell'},state,np.arange(3))
        np.testing.assert_allclose(result[0],[3.3,np.log(20),np.log(.05)])
        self.assertEqual(result[1,0],result[2,0])
        self.assertLess(result[2,1],result[1,1])
        self.assertLess(result[2,2],result[1,2])
        np.testing.assert_allclose(result[:,0],3.3*(1-state['persistent']))
        self.assertTrue(np.all(np.exp(result[:,1])>=20.-1e-13))

        linear=Observation(None,electrical,'linear')
        linear_result=linear.coordinates(p,{'cell':'cell'},state,np.arange(3))
        np.testing.assert_array_equal(linear_result[:,0],result[:,0])
        self.assertLess(linear_result[2,1],linear_result[1,1])
        self.assertLess(linear_result[2,2],linear_result[1,2])
        self.assertTrue(np.all(np.exp(linear_result[:,1])>=20.-1e-13))

    def test_initial_characterization_does_not_change_existing_reference_scale(self):
        electrical=dict(cells={'a':dict(capacity_ah=3.3,tau_25_s=20.,r_25_ohm=.05)},reference_capacity_ah=3.3)
        observer=Observation(None,electrical)
        p=np.zeros(25);p[6]=3.3;p[7]=np.log(20);p[8]=np.log(.05)
        state=dict(persistent=np.array([.1]),labile=np.array([.2]))
        old=observer.coordinates(p,{'cell':'a'},state,np.array([0]))
        observer.electrical['cells']['b']=dict(capacity_ah=3.5,tau_25_s=100.,r_25_ohm=.1)
        np.testing.assert_array_equal(old,observer.coordinates(p,{'cell':'a'},state,np.array([0])))

    def test_mature_precursor_impedes_transport_before_capacity_loss(self):
        electrical=dict(cells={'a':dict(capacity_ah=3.3,tau_25_s=20.,r_25_ohm=.05)})
        observer=Observation(None,electrical,'linear')
        p=np.zeros(27);p[6]=3.3;p[7]=np.log(20);p[8]=np.log(.05);p[9:12]=[10.,2.,5.];p[21]=1.
        state=dict(persistent=np.array([0.,.1]),young=np.zeros(2),mature=np.array([.1,0.]),labile=np.array([.1,0.]))
        result=observer.coordinates(p,{'cell':'a'},state,np.arange(2))
        self.assertGreater(result[0,0],result[1,0])
        np.testing.assert_allclose(result[0,1:],result[1,1:],atol=1e-14)

    def test_recoverable_capacity_after_recharge_keeps_permanent_loss(self):
        electrical=dict(cells={'a':dict(capacity_ah=3.3,tau_25_s=20.,r_25_ohm=.05)},reference_capacity_ah=3.3)
        observer=Observation(None,electrical,'linear')
        p=np.zeros(31);p[6]=3.3;p[7]=np.log(20);p[8]=np.log(.05)
        state=dict(persistent=np.full(4,.1),labile=.2*np.exp(-np.arange(4)))
        legacy=observer.coordinates(p,{'cell':'a'},state,np.arange(4))
        for fraction in (.25,1.):
            p[30]=fraction
            result=observer.coordinates(p,{'cell':'a'},state,np.arange(4))
            self.assertTrue(np.all(np.diff(result[:,0])>0))
            self.assertTrue(np.all(result[:,0]<=3.3*.9))
            self.assertTrue(np.all(result[:,0]>=3.3*(1-state['persistent']-state['labile'])))
            np.testing.assert_array_equal(result[:,1:],legacy[:,1:])
        p[30]=0.
        np.testing.assert_array_equal(legacy,observer.coordinates(p[:30],{'cell':'a'},state,np.arange(4)))
        p[30]=1.01
        with self.assertRaises(ValueError):observer.coordinates(p,{'cell':'a'},state,np.arange(4))
