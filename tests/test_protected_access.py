import math
import unittest

import numpy as np
from scipy.optimize import brentq

from scripts.battery_models.protected_access import interval


class ProtectedStock(unittest.TestCase):
    def test_rest_recovers_only_blocked_stock(self):
        d,b=interval(.2,.3,20.,0.,0.,.001,.2,.01,1.,.1)
        self.assertEqual(d,.2)
        self.assertAlmostEqual(b,.3*math.exp(-2),places=15)

    def test_fully_blocked_stock_cannot_be_destroyed(self):
        d,b=interval(.25,.75,100.,10.,10.,.001,2.,.01,10.,0.)
        self.assertEqual(d,.25)
        self.assertEqual(b,.75)

    def test_without_recovery_destruction_preserves_blocked_stock(self):
        d,b=interval(.1,.6,100.,2.,0.,.001,2.,.01,0.,0.)
        self.assertGreater(d,.1)
        self.assertLessEqual(d,.4+1e-12)
        self.assertAlmostEqual(b,.6,places=14)

    def test_no_blocking_matches_analytical_passivation(self):
        a,d0=.001,.0001
        d,b=interval(0.,0.,10.,.2,0.,a,0.,d0,0.,0.)
        expected=brentq(lambda d:-(1+d0)*np.log1p(-d)-d-a*2,0.,.999)
        self.assertAlmostEqual(d,expected,delta=2e-10)
        self.assertEqual(b,0.)

    def test_coupled_refinement_and_stock(self):
        args=(.002,1.,.01,20.,.3)
        full=interval(.1,.2,10.,.03,.1,*args)
        split=interval(*interval(.1,.2,4.,.03,.1,*args),6.,.03,.1,*args)
        np.testing.assert_allclose(full,split,atol=2e-10)
        self.assertGreaterEqual(full[0],.1)
        self.assertGreaterEqual(full[1],0.)
        self.assertLessEqual(sum(full),1.)

    def test_invalid_partition_rejected(self):
        with self.assertRaises(ValueError):
            interval(.8,.3,1.,0.,0.,.001,1.,.01,1.,.1)


if __name__=='__main__':unittest.main()
