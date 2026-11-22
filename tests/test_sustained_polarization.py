import unittest
import numpy as np
from scipy.integrate import quad
from scripts.battery_models.sustained_polarization import held


class SustainedPolarizationTests(unittest.TestCase):
    def test_exact_integral_across_scales_and_sign_changes(self):
        for ratio in (1e-9,1e-5,.01,.1,1.,10.,1e3):
            for initial in (-.1,0.,.1):
                tau=40.;duration=ratio*tau;current=3.;q=3.3
                weights,end=held([duration],[current],[tau],q,initial)
                target=current*tau/(3600*q)
                expected=quad(lambda u:(initial*np.exp(-ratio*u)+target*(-np.expm1(-ratio*u)))**2,0,1,epsabs=1e-16)[0]*duration
                self.assertAlmostEqual(weights[0]/expected,1.,places=10)
                self.assertAlmostEqual(end,initial*np.exp(-ratio)+target*(-np.expm1(-ratio)),places=14)

    def test_partition_and_variable_temperature_memory(self):
        dt=np.array([100.,30.,1000.]);current=np.array([3.,-5.,0.]);tau=np.array([20.,200.,50.])
        weight,end=held(dt,current,tau,3.3,.02)
        fine,other=held(np.repeat(dt/17,17),np.repeat(current,17),np.repeat(tau,17),3.3,.02)
        np.testing.assert_allclose(weight,fine.reshape(3,17).sum(axis=1),rtol=2e-14,atol=1e-16)
        self.assertAlmostEqual(end,other,places=15)
        self.assertGreater(weight[-1],0.)

    def test_sustained_current_remains_after_transient_decays(self):
        weight,end=held([10000.],[3.],[20.],3.)
        target=20/3600
        self.assertAlmostEqual(end,target,places=15)
        self.assertAlmostEqual(weight[0],target**2*(10000.-30.),places=12)
