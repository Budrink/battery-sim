import unittest
import numpy as np

from scripts.battery_models.polarization_shape import basis, evaluate, stored
from scripts.battery_models.e66_module_response import heat_driver


class PolarizationShapeTests(unittest.TestCase):
    def test_linear_limit(self):
        current = 150*np.sin(np.arange(4000)/17)
        branches = [(3., .5), (100., 3.)]
        raw = basis(current, branches)
        heat, ledger = evaluate(raw, 1e8, ledger=True)
        full, _ = heat_driver(current, branches, 'linear_square')
        ohmic, _ = heat_driver(current, [], 'linear_square')
        np.testing.assert_allclose(heat, full-ohmic, rtol=1e-9, atol=1e-8)
        self.assertLess(ledger['residual_max'], 1e-6)

    def test_nonlinear_energy_and_passivity(self):
        current = np.r_[np.zeros(30), np.full(300, 300.), np.full(300, -300.), np.zeros(300)]
        raw = basis(current, [(3., .5), (100., 3.)])
        heat, ledger = evaluate(raw, 150., ledger=True)
        self.assertTrue(np.all(heat >= 0))
        self.assertLess(ledger['residual_max'], 1e-5)
        self.assertGreater(heat[-200], 0.)  # Stored polarization relaxes at I=0.
        self.assertTrue(np.all(stored(current, 3., .5, 150.) >= 0))

    def test_energy_derivative_equals_voltage(self):
        j = np.array([-200., -1., 0., 1., 200.]); tau = 100.; ratio = 2.; scale = 80.
        eps = 1e-4
        derivative = (stored(j+eps, tau, ratio, scale)-stored(j-eps, tau, ratio, scale))/(2*eps*tau)
        np.testing.assert_allclose(derivative, ratio*scale*np.arcsinh(j/scale), rtol=1e-7, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
