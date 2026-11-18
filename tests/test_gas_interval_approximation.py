"""Numerical research regressions; these do not qualify the full gas solver."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_gas_large_step import Fixture, collocation, radau_tableau
from probe_gas_interval_trajectory import scatter, validate_transition


class GasIntervalTests(unittest.TestCase):
    def test_tableau_integrates_polynomials_and_is_cached(self):
        for stages in (1, 3, 7, 9, 13):
            c, a = radau_tableau(stages)
            self.assertIs(radau_tableau(stages)[1], a)
            self.assertFalse(a.flags.writeable)
            for degree in range(stages):
                np.testing.assert_allclose(a @ c**degree, c**(degree+1)/(degree+1),
                                           rtol=2e-11, atol=2e-14)

    def test_analytic_jacobian_against_independent_differences(self):
        f = Fixture("derivative", [800, 400, 300, 500], [4, 1, 2, 3],
                    capacity=[0, 2, 100, 0], volumes=[.5, 1, 2, 4])
        rng = np.random.default_rng(9127)
        for _ in range(32):
            z = np.r_[np.log(f.initial)+rng.normal(0, .3, 8), rng.normal(0, 2, 3)]
            def residual(state):
                y = np.exp(state[:8]); m, e = f.generator(y, f.k*state[8:])
                return np.r_[m@y[:4], e@y[4:], state[8:]*abs(state[8:])-f.pressure_squared(y)]
            exact = np.vstack(f.stage_jacobian(z))
            numerical = np.zeros_like(exact)
            for k in range(len(z)):
                delta = np.zeros_like(z); delta[k] = 1e-6
                numerical[:, k] = (residual(z+delta)-residual(z-delta))/(2e-6)
            self.assertLess(np.max(abs(exact-numerical)/(1+abs(numerical))), 1e-6)

    def test_optimized_coefficients_preserve_mean_and_face_ledgers(self):
        f = Fixture("hot", [873.15, 298.15, 298.15, 298.15], [1]*4)
        diagnostic = {}
        analytic = collocation(f, f.initial, .2, 7, diagnostic)
        numerical = collocation(f, f.initial, .2, 7, analytic_jacobian=False)
        np.testing.assert_allclose(analytic, numerical, rtol=1e-8, atol=1e-9)
        self.assertLess(diagnostic["max_mean_face_continuity_error"], 1e-12)
        for field, key in enumerate(("mass_operator", "energy_operator")):
            operator = validate_transition(diagnostic[key])
            np.testing.assert_allclose(operator@f.initial[4*field:4*field+4],
                                       analytic[4*field:4*field+4], atol=1e-8, rtol=1e-8)

    def test_closed_face_and_scatter_inventory_budget(self):
        f = Fixture("blocked", [873.15, 298.15, 298.15, 298.15], [4, 1, 1, 1], blocked=True)
        diagnostic = {}; collocation(f, f.initial, .2, 7, diagnostic)
        pm = validate_transition(diagnostic["mass_operator"])
        pe = validate_transition(diagnostic["energy_operator"])
        np.testing.assert_array_equal(pm[2:, :2], np.zeros((2, 2)))
        state = np.zeros((6, 4)); state[0], state[1] = f.initial[:4], f.initial[4:]
        state[2, 0] = 1.; state[3] = .2*state[0]; state[4] = .1*state[0]; state[5] = .3*state[0]
        rng = np.random.default_rng(935)
        for _ in range(20):
            result, balance = scatter(state, pm, pe, 32, rng)
            self.assertLess(balance, 1e-12)
            np.testing.assert_array_equal(result[2, 2:], [0., 0.])
            self.assertTrue(np.all(result[4] <= result[0]))

    def test_invalid_operator_is_not_clipped_or_renormalized(self):
        negative = np.eye(4); negative[0, 0] += .01; negative[1, 0] = -.01
        with self.assertRaisesRegex(ValueError, "Negative"):
            validate_transition(negative)
        bad_sum = np.eye(4); bad_sum[0, 0] = .9
        with self.assertRaisesRegex(ValueError, "Nonconservative"):
            validate_transition(bad_sum)

    def test_graded_time_keeps_physical_interval_and_ledgers(self):
        f = Fixture("graded", [600, 400, 300, 300], [3, 1, 1, 1], volumes=[.5, 1, 2, 4])
        f.k *= 100.
        diagnostic = {}; result = collocation(f, f.initial, .2, 5, diagnostic,time_power=2)
        self.assertEqual(diagnostic["physical_stage_fraction"][-1], 1.)
        nodes,_ = radau_tableau(5)
        np.testing.assert_allclose(diagnostic["physical_stage_fraction"], nodes**2)
        self.assertLess(diagnostic["physical_stage_fraction"][0], nodes[0])
        self.assertLess(diagnostic["max_mean_face_continuity_error"], 1e-12)
        for field, key in enumerate(("mass_operator", "energy_operator")):
            matrix = validate_transition(diagnostic[key])
            np.testing.assert_allclose(matrix@f.initial[4*field:4*field+4],
                                       result[4*field:4*field+4],rtol=1e-8,atol=1e-8)
        # This high-conductance closed fixture is fully relaxed by 0.2 s.
        t, p = f.observables(result)
        np.testing.assert_allclose(t, [340.]*4,rtol=.005)
        np.testing.assert_allclose(p, [8.5/7.5]*4,rtol=.006)


if __name__ == "__main__":
    unittest.main()
