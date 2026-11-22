import unittest
import numpy as np
from scripts.battery_models.ncr_pulse_exposure import held_filter, remove_fresh_series_drop


class PulseExposureTests(unittest.TestCase):
    def test_series_drop_sign_and_measured_temperature(self):
        np.testing.assert_allclose(remove_fresh_series_drop([4.,3.5,3.7],[2.,-2.,0.],[25.,25.,25.],.05,4.),[3.9,3.6,3.7])
        t=np.array([0.,25.,45.]);i=np.array([-3.,2.,0.]);resistance=.05*np.exp(4*(298.15/(t+273.15)-1))
        np.testing.assert_allclose(remove_fresh_series_drop(3.8+i*resistance,i,t,.05,4.),3.8)
        with self.assertRaises(ValueError):remove_fresh_series_drop([4.],[1.],[-274.],.05,4.)

    def test_constant_step_and_rest_exact(self):
        e,z=held_filter([2.],[3.],4.)
        self.assertAlmostEqual(z,3*(1-np.exp(-.5)))
        self.assertAlmostEqual(e[0],18*(1-np.exp(-1)))
        r,end=held_filter([5.],[0.],4.,z)
        self.assertAlmostEqual(end,z*np.exp(-1.25))
        self.assertAlmostEqual(r[0],z*z*2*(1-np.exp(-2.5)))

    def test_subdivision_and_file_boundary_invariance(self):
        e,z=held_filter([4.,8.,3.],[2.,-3.,0.],7.,.3)
        fine,end=held_filter(np.repeat([.4,.8,.3],10),np.repeat([2.,-3.,0.],10),7.,.3)
        np.testing.assert_allclose(fine.reshape(3,10).sum(axis=1),e,rtol=2e-14)
        self.assertAlmostEqual(end,z)
        a,c=held_filter([4.],[2.],7.,.3);b,d=held_filter([8.,3.],[-3.,0.],7.,c)
        np.testing.assert_array_equal(np.r_[a,b],e);self.assertEqual(d,z)

    def test_pulses_persist_while_dc_settles(self):
        dt=np.ones(10000);dc,_=held_filter(dt,np.ones(10000),14.)
        pulse,_=held_filter(dt,np.tile([0.,2.],5000),14.)
        self.assertLess(dc[5000:].sum(),1e-20)
        self.assertGreater(pulse[5000:].sum(),4000.)
        self.assertGreaterEqual(pulse.min(),0.)
        with self.assertRaises(ValueError):held_filter([0.],[1.],14.)
