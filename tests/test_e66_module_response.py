import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from battery_models.e66_module_response import replay, heat_driver
from battery_models.e66_module_audit import SURFACE


def data(current=0., rows=2000):
    values = dict(RecordingTime=np.arange(rows, dtype=float),
                  AVL_Current=np.full(rows, current), Ambient=np.full(rows, 25.))
    for name in SURFACE:
        values[name] = np.full(rows, 40.)
    for suffix in ('1', '5', '7'):
        values['CoolingPlate'+suffix] = np.full(rows, 25.)
    return values


class ModuleResponseTests(unittest.TestCase):
    def test_analytic_passive_cooling_and_energy(self):
        p = [.002, .01, .004, .001, 1e-6]
        trace = data()
        states, _, _, residual = replay(p, trace)
        matrix = np.array([[-.002, .002], [.01, -.015]])
        exact = 25.+expm(matrix*1999)@np.full(2, 15.)
        np.testing.assert_allclose(states[-1], exact, atol=1e-9)
        self.assertLess(residual, 1e-10)
        self.assertTrue(np.all(np.diff(states, axis=0) <= 1e-10))

    def test_joule_heating_equilibrium_and_no_target_feedback(self):
        p = [.002, .01, .004, .001, 1e-6]
        trace = data(100., rows=40000)
        states, _, _, residual = replay(p, trace)
        # Ccore/Cshell=5; heat at equilibrium=5*1e-6*100^2.
        self.assertAlmostEqual(states[-1, 1], 35., places=7)
        self.assertAlmostEqual(states[-1, 0], 40., places=7)
        for name in SURFACE:
            trace[name][1:] = -1000.
        changed, _, _, _ = replay(p, trace)
        np.testing.assert_equal(changed, states)
        self.assertLess(residual, 1e-10)

    def test_clock_gap_rejected(self):
        trace = data(); trace['RecordingTime'][100:] += 1.
        with self.assertRaises(ValueError):
            replay([.002, .01, .004, .001, 1e-6], trace)

    def test_rc_heat_exact_step_and_energy(self):
        current = np.full(3000, 100.)
        tau, ratio = 3., .5
        heat, residual = heat_driver(current, [(tau, ratio)], 'right_hold')
        integral = 1-2*tau*(1-np.exp(-1/tau))+tau/2*(1-np.exp(-2/tau))
        self.assertAlmostEqual(heat[0], 10000*(1+ratio*integral), places=8)
        self.assertAlmostEqual(heat[-1], 15000., places=7)
        self.assertLess(residual, 1e-8)
        changing = np.sin(np.arange(3000)/3)*150
        for mode in ('linear_square', 'left_hold', 'right_hold'):
            heat, residual = heat_driver(changing, [(3., .5), (100., 3.)], mode)
            self.assertTrue(np.all(heat >= 0))
            self.assertLess(residual, 1e-7)


if __name__ == '__main__':
    unittest.main()
