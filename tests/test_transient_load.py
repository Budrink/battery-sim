import unittest
import numpy as np
from scipy.integrate import quad

from scripts.battery_models.transient_load import threshold_weight


class ThresholdExposureTests(unittest.TestCase):
    def test_zero_and_below_threshold(self):
        dt=np.array([1e-8,.1,3.,100.]);tau=3.
        weight=4*tau/2*(-np.expm1(-2*dt/tau))
        np.testing.assert_array_equal(threshold_weight(weight,dt,tau,0.),weight)
        np.testing.assert_array_equal(threshold_weight(weight,dt,tau,2.),np.zeros(4))

    def test_exact_against_independent_quadrature(self):
        tau=3.
        for threshold in [.1,1.,3.25]:
            for ratio in [1.+1e-8,1.01,1.2,2.,10.]:
                for dt in [1e-8,.001,.1,3.,100.]:
                    amplitude=threshold*ratio
                    weight=amplitude**2*tau/2*(-np.expm1(-2*dt/tau))
                    actual=threshold_weight([weight],[dt],tau,threshold)[0]
                    limit=min(dt,tau*np.log(ratio))
                    # Unit-interval quadrature avoids losing extremely short
                    # threshold crossings in an absolute integration tolerance.
                    expected=limit*quad(lambda u:(threshold*np.expm1(np.log(ratio)-u*limit/tau))**2,0.,1.,epsabs=1e-30,epsrel=1e-12)[0]
                    self.assertAlmostEqual(actual/max(expected,1e-100),1.,delta=8e-8)
                    self.assertLessEqual(actual,weight*(1+1e-12))

    def test_partition_and_monotonicity(self):
        tau=3.;amplitude=5.;dt=np.array([.01,.2,.79,4.,20.])
        starts=amplitude*np.exp(-np.r_[0.,np.cumsum(dt[:-1])]/tau)
        parts=starts**2*tau/2*(-np.expm1(-2*dt/tau))
        whole=amplitude**2*tau/2*(-np.expm1(-2*dt.sum()/tau))
        prior=whole
        for threshold in [0.,.1,1.,3.25,4.9,5.]:
            value=threshold_weight([whole],[dt.sum()],tau,threshold)[0]
            self.assertAlmostEqual(value,threshold_weight(parts,dt,tau,threshold).sum(),places=12)
            self.assertLessEqual(value,prior);prior=value


if __name__=='__main__':unittest.main()
