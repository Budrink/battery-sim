import unittest

import numpy as np
from scipy.optimize import brentq

from scripts.battery_models.state_aging_pair import trajectory,SparseHistogram,add_histogram


class StateAgingPair(unittest.TestCase):
    def test_sparse_histogram_preserves_duplicate_signed_moments(self):
        rng=np.random.default_rng(11)
        sparse=SparseHistogram((100,20));dense=np.zeros((100,20))
        for _ in range(4):
            rows=rng.integers(0,100,1000);cols=rng.integers(0,20,1000)
            values=rng.normal(size=1000)
            add_histogram(sparse,rows,cols,values)
            add_histogram(dense,rows,cols,values)
        np.testing.assert_allclose(sparse.finish().toarray(),dense,atol=2e-15,rtol=1e-14)

    @staticmethod
    def case(dose):
        dose=np.asarray(dose,dtype=float)
        return dict(dose=dose[:,None],voltage=np.array([3.7]),positions=np.arange(len(dose)+1))

    def test_passivation_only_against_implicit_analytical_solution(self):
        # Integrating dD/dx=(1-D)*a/(D+d0) gives
        # -(1+d0)*log(1-D)-D=a*x, independently of the RK implementation.
        a,d0=.001,.02
        c=self.case(np.full(4000,.001))
        got=trajectory([np.log(a),-100.,np.log(d0)],c,'state')[-1]
        expected=1-brentq(lambda d:-(1+d0)*np.log1p(-d)-d-a*4,0.,.999)
        self.assertAlmostEqual(got,expected,delta=1e-10)

    def test_state_voltage_reduces_to_state_at_reference_voltage(self):
        p=np.log([.001,.2,.01]);c=self.case(np.full(100,.01))
        np.testing.assert_allclose(trajectory(p,c,'state'),trajectory([*p,10.],c,'state_voltage'),atol=1e-14)

    def test_rest_no_damage_and_finite_healthy_stock(self):
        p=[*np.log([.001,3.,.01]),5.]
        c=self.case([.01]*100+[0.]*100+[.01]*100)
        y=trajectory(p,c,'state_voltage',4)
        self.assertTrue(np.all(np.diff(y)<=0.))
        self.assertTrue(np.all((y>0.)&(y<=1.)))
        np.testing.assert_array_equal(y[100:201],np.full(101,y[100]))

    def test_fitted_power_two_is_fixed_power_and_fractional_power_stays_finite(self):
        p=[*np.log([.001,.2,.01]),5.]
        c=self.case(np.full(100,.01))
        np.testing.assert_allclose(trajectory(p,c,'state_voltage'),
                                   trajectory([*p,2.],c,'state_voltage_power'),atol=1e-14)
        y=trajectory([*p,.4],c,'state_voltage_power',4)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertTrue(np.all(np.diff(y)<=0.))


if __name__=='__main__':unittest.main()
