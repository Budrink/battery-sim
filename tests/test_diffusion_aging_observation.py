import unittest
import numpy as np
from scripts.battery_models.diffusion_aging_observation import parameters


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.p=np.r_[np.zeros(6),3.25,np.log(30.),np.log(.05),5.,2.,3.,1.,20.,4.]
        self.boundary=dict(initial_tau_s=20.,initial_r_ohm=.06,tau_reference_s=30.,
            r_reference_ohm=.05,temperature_c=32.,initial_temperature_c=32.)

    def test_fresh_initial_characterization_is_preserved(self):
        for shared in (False,True):
            result=parameters(self.p,0.,0.,**self.boundary,shared_damage_transport=shared)
            np.testing.assert_allclose(result,[3.25,np.log(20.),np.log(.06)],rtol=1e-14)

    def test_shared_damage_increment_is_independent_of_fresh_cell(self):
        increments=[]
        for tau in (15.,45.):
            boundary=dict(self.boundary,initial_tau_s=tau,temperature_c=25.,initial_temperature_c=25.)
            fresh=parameters(self.p,0.,0.,**boundary,shared_damage_transport=True)
            aged=parameters(self.p,.2,.03,**boundary,shared_damage_transport=True)
            increments.append(np.exp(aged[1:])-np.exp(fresh[1:]))
        np.testing.assert_allclose(increments[0],increments[1],rtol=1e-14)

    def test_reference_cell_retains_original_additive_law(self):
        boundary=dict(self.boundary,initial_tau_s=30.,initial_r_ohm=.05,initial_temperature_c=25.)
        for temperature in (5.,25.,45.):
            boundary['temperature_c']=temperature
            a=parameters(self.p,[0.,.1,.5],[0.,.1,.01],**boundary)
            b=parameters(self.p,[0.,.1,.5],[0.,.1,.01],**boundary,shared_damage_transport=True)
            np.testing.assert_allclose(a,b,rtol=1e-14)

    def test_hotter_boundary_does_not_add_charge(self):
        cold=parameters(self.p,.2,.03,**dict(self.boundary,temperature_c=10.),shared_damage_transport=True)
        hot=parameters(self.p,.2,.03,**dict(self.boundary,temperature_c=40.),shared_damage_transport=True)
        self.assertEqual(cold[0],hot[0]);self.assertTrue(np.all(hot[1:]<cold[1:]))

    def test_distinct_labile_resistance_preserves_stock_and_fresh_boundary(self):
        old=parameters(self.p,.2,.1,**self.boundary,shared_damage_transport=True)
        same=parameters(self.p,.2,.1,**self.boundary,shared_damage_transport=True,labile_resistance_coefficient=3.)
        np.testing.assert_allclose(old,same,rtol=1e-14)
        separate=parameters(self.p,.2,.1,**self.boundary,shared_damage_transport=True,labile_resistance_coefficient=1.)
        np.testing.assert_array_equal(old[:2],separate[:2])
        self.assertAlmostEqual(np.exp(separate[2]),.06+.05*np.expm1(.7))
        with self.assertRaises(ValueError):parameters(self.p,.2,.1,**self.boundary,labile_resistance_coefficient=-1.)

    def test_invalid_damage_and_temperature_rejected(self):
        with self.assertRaises(ValueError):parameters(self.p,.8,.3,**self.boundary)
        with self.assertRaises(ValueError):parameters(self.p,.1,.1,**dict(self.boundary,temperature_c=-273.15))


if __name__=='__main__':unittest.main()
