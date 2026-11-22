import unittest

import numpy as np
from scipy.integrate import solve_ivp

from battery_models.voltage_cutoff import constant_current


def model():
    return dict(soc=[0., 1.], ocv_v=[3., 4.], r0_ohm=[.1, .1],
                rc_branches=[dict(resistance_ohm=.2, tau_s=20., capacitance_f=100.)])


class VoltageCutoffTests(unittest.TestCase):
    def test_ohmic_cutoff_is_not_empty_stock(self):
        m = model(); m['rc_branches'] = []
        r = constant_current(m, -1., 4000., capacity_ah=1., cutoff_v=3.4)
        self.assertEqual(r['event'], 'voltage_cutoff')
        self.assertAlmostEqual(r['elapsed_s'], 1800.)
        self.assertAlmostEqual(r['delivered_ah'], .5)
        self.assertAlmostEqual(r['final_soc'], .5)

    def test_rest_recovers_voltage_not_charge(self):
        r = constant_current(model(), -1., 4000., capacity_ah=1., cutoff_v=3.4)
        rest = constant_current(model(), 0., 400., capacity_ah=1., initial_soc=r['final_soc'],
                                initial_polarization_v=r['final_polarization_v'])
        self.assertGreater(rest['voltage_v'][-1], r['voltage_v'][-1]+.29)
        self.assertEqual(rest['signed_charge_ah'], 0.)
        self.assertEqual(rest['final_soc'], r['final_soc'])
        self.assertGreater(rest['branch_heat_j'], 0.)
        self.assertAlmostEqual(rest['branch_heat_j'], -rest['branch_storage_change_j'], places=9)

    def test_independent_kirchhoff_ode_and_resolution(self):
        m = model()
        def rhs(t, y): return [-1/3600, (-1-y[1]/.2)/100]
        def stop(t, y): return 3+y[0]-.1+y[1]-3.5
        stop.terminal = True; stop.direction = -1
        ode = solve_ivp(rhs, (0, 3600), [1., 0.], events=stop, rtol=1e-11, atol=1e-12)
        for step in (10., 1., .1):
            r = constant_current(m, -1., 3600., capacity_ah=1., cutoff_v=3.5, sample_s=step)
            self.assertAlmostEqual(r['elapsed_s'], ode.t_events[0][0], places=6)
            self.assertLess(abs(r['energy_residual_j']), 1e-8)
            self.assertLess(r['branch_max_interval_residual_j'], 1e-8)

    def test_domain_is_not_voltage_cutoff(self):
        r = constant_current(model(), -1., 4000., capacity_ah=1., cutoff_v=1.)
        self.assertEqual(r['event'], 'model_domain_boundary')
        self.assertAlmostEqual(r['delivered_ah'], 1.)
        self.assertGreater(r['voltage_v'][-1], 1.)

    def test_charge_and_immediate_cutoff(self):
        r = constant_current(model(), 1., 4000., capacity_ah=1., initial_soc=.2, cutoff_v=3.8)
        self.assertEqual(r['event'], 'voltage_cutoff')
        self.assertAlmostEqual(r['final_soc'], .5, places=6)
        r = constant_current(model(), -1., 10., capacity_ah=1., initial_soc=.2, cutoff_v=3.4)
        self.assertEqual(r['elapsed_s'], 0.)
        self.assertEqual(r['delivered_ah'], 0.)

    def test_no_extrapolation_or_active_branch(self):
        with self.assertRaises(ValueError): constant_current(model(), -1., 10., capacity_ah=1., initial_soc=1.1)
        m = model(); m['rc_branches'][0]['resistance_ohm'] = -.1
        with self.assertRaises(ValueError): constant_current(m, -1., 10., capacity_ah=1.)


if __name__ == '__main__': unittest.main()
