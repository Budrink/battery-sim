import unittest
import numpy as np
from scripts.battery_models.capacity_fit_loss import residual


class CapacityFitLossTests(unittest.TestCase):
    def test_mean_square_retains_systematic_error_without_quartic_weight(self):
        coherent=np.full(20,.5)
        got=residual(coherent,law='mean-square-v1')
        self.assertAlmostEqual(float(got@got),25.)
        spike=np.zeros(20);spike[7]=.5
        ordinary=residual(spike,law='mean-square-v1')
        amplified=residual(spike,tolerance_priority=True)
        self.assertAlmostEqual(float(ordinary@ordinary),25./20)
        self.assertGreater(float(amplified@amplified),20*float(ordinary@ordinary))
        self.assertEqual(len(ordinary),len(spike))

    def test_quadratic_near_zero_and_bounded_outlier_influence(self):
        for z in [0., 1e-8, .5, 1., 10., 1000.]:
            got = residual([.1*z], law='soft-l1-v1')[0]
            expected = 2*z*z/(np.hypot(1., z)+1)
            self.assertAlmostEqual(got*got, expected, places=10)
        for z in [1., 10., 1000.]:
            h=1e-4
            cost=lambda x: float(residual([.1*x],law='soft-l1-v1')[0]**2/2)
            slope=(cost(z+h)-cost(z-h))/(2*h)
            self.assertAlmostEqual(slope,z/np.hypot(1.,z),places=6)

    def test_no_adjacent_fluctuation_target_or_input_mutation(self):
        errors=np.array([.02, .4, -.08, .1]); original=errors.copy()
        r=residual(errors,law='soft-l1-v1')
        shuffled=residual(errors[[2,0,3,1]],law='soft-l1-v1')
        self.assertEqual(len(r),len(errors))
        np.testing.assert_array_equal(errors,original)
        np.testing.assert_array_equal(shuffled,r[[2,0,3,1]])

    def test_legacy_reproduced_and_ambiguous_modes_refused(self):
        error=np.array([.1,-.2,.3]); z=error/.1
        expected=np.r_[z*np.sqrt(1+z*z)/np.sqrt(3),.35*np.diff(z)/np.sqrt(2)]
        np.testing.assert_allclose(residual(error,tolerance_priority=True),expected)
        with self.assertRaises(ValueError):
            residual(error,law='soft-l1-v1',tolerance_priority=True)
