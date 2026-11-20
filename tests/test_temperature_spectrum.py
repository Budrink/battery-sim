import unittest

import numpy as np

from scripts.battery_models.characterization import SOC
from scripts.battery_models.electrical_campaign import row
from scripts.battery_models.temperature_spectrum import evaluate, solve


class TemperatureSpectrumTests(unittest.TestCase):
    def model(self):
        return dict(electrical_model='temperature_dependent_rc_spectrum',
            c20_discharge_capacity_ah=3., ocv_v=(3+SOC).tolist(),
            r0_ohm=[.02]*len(SOC), r0_alpha_per_k=.04, temperature_reference_c=0.,
            temperature_rc_branches=[dict(r1_soc=[0., .1, .2, 1.],
                r1_ohm_by_soc=[r]*4, r1_alpha_per_k=.03, capacitance_f=c)
                for r, c in ((.015, 200.), (.04, 2500.))])

    def test_constant_current_matches_analytic_two_timescales_and_energy(self):
        model = self.model()
        t = np.r_[0., 0., np.geomspace(.001, 1000., 500)]
        i = np.full(len(t), -2.)
        trace = dict(time=t, current=i, ah=i*t/3600, temperature_c=np.zeros(len(t)), voltage=np.zeros(len(t)))
        metrics, voltage = evaluate(model, trace, -2., 17.)
        expected = 4+i*t/(3600*3)+i*.02
        for resistance, cap in ((.015, 200.), (.04, 2500.)):
            expected += i*resistance*(1-np.exp(-(t+17)/(resistance*cap)))
        np.testing.assert_allclose(voltage, expected, atol=1e-12)
        self.assertLess(metrics['rc_max_interval_residual_j'], 1e-10)
        self.assertAlmostEqual(metrics['rc_work_j'], metrics['rc_resistor_heat_j']+metrics['rc_storage_change_j'], places=9)
        self.assertGreater(metrics['instantaneous_heat_right_endpoint_j'], 0.)

    def test_fit_keeps_ocv_capacity_and_recovers_dynamic_voltage(self):
        model = self.model()
        t = np.arange(0., 1801., 2.)
        i = np.array([-3., 0., 2., -1.])[(t//71).astype(int)%4]
        trace = dict(time=t, current=i, ah=np.r_[0., np.cumsum(i[1:])*2/3600],
                     temperature_c=4*np.sin(t/300), voltage=np.zeros(len(t)))
        _, trace['voltage'] = evaluate(model, trace)
        seed = self.model()
        seed['r0_ohm'] = [.018]*len(SOC)
        seed['temperature_rc_branches'][0]['capacitance_f'] = 240.
        seed['temperature_rc_branches'][1]['capacitance_f'] = 2200.
        r = row('synthetic', trace); r['weight'] = 1.
        fitted = solve([r], seed)
        metrics, _ = evaluate(fitted, trace)
        self.assertEqual(fitted['ocv_v'], seed['ocv_v'])
        self.assertEqual(fitted['c20_discharge_capacity_ah'], 3.)
        self.assertLess(metrics['voltage_rmse_v'], .0001)
        self.assertLess(metrics['rc_max_interval_residual_j'], 1e-10)


if __name__ == '__main__':
    unittest.main()
