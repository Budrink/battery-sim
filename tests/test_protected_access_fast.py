import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.battery_models.protected_access import simulate as reference
from scripts.battery_models.protected_access_fast import Simulator


class ProtectedIntegrator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory(prefix='protected-stock-test-')
        cls.simulate=Simulator(Path(cls.folder.name))

    @classmethod
    def tearDownClass(cls):cls.folder.cleanup()

    def test_independent_solver_across_intermittent_loads(self):
        rng=np.random.default_rng(11)
        dt=10**rng.uniform(-3,1,80)
        q=10**rng.uniform(-6,-1,(80,1));q[20:40]=0
        case=dict(edges=np.r_[0.,np.cumsum(dt)],dose=q,absolute_dose=2*q,
                  voltage=np.array([3.7]),positions=np.arange(81))
        for p in [[*np.log([.001,.3,.0001]),0.,math.log(20.),math.log(.5)],
                  [*np.log([.01,2.,.01]),0.,math.log(100.),math.log(10.)]]:
            actual=self.simulate(p,case);expected=reference(p,case)
            for field in ('damage','blocked_stock','available'):
                np.testing.assert_allclose(actual[field],expected[field],rtol=2e-7,atol=2e-9)
            self.assertTrue(np.all(np.diff(actual['damage'])>=0))
            self.assertTrue(np.all(actual['available']>=0))
            np.testing.assert_allclose(actual['damage']+actual['blocked_stock']+actual['available'],1.,atol=2e-16)

    def test_no_load_changes_neither_stock_nor_capacity(self):
        case=dict(edges=np.arange(5,dtype=float),dose=np.zeros((4,1)),absolute_dose=np.zeros((4,1)),
                  voltage=np.array([3.7]),positions=np.arange(5))
        p=[*np.log([.001,.3,.01]),0.,math.log(20.),math.log(.5)]
        actual=self.simulate(p,case)
        np.testing.assert_array_equal(actual['damage'],np.zeros(5))
        np.testing.assert_array_equal(actual['prediction'],np.ones(5))

    def test_time_must_move_forward(self):
        case=dict(edges=np.zeros(3),dose=np.zeros((2,1)),absolute_dose=np.zeros((2,1)),
                  voltage=np.array([3.7]),positions=np.arange(3))
        with self.assertRaises(ValueError):self.simulate([0.,0.,0.,0.,0.,0.],case)


if __name__=='__main__':unittest.main()
