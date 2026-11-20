import unittest
from pathlib import Path
import tempfile

import numpy as np

from scripts.battery_models.characterization import SOC, filtered_current
from scripts.battery_models.turnigy import initial_boundary, predict, csv_boundary_row


class TurnigyBoundaryTests(unittest.TestCase):
    def test_recorded_step_clock_restores_cc_charge_and_rc_without_target_shift(self):
        first = {'Status': 'DCH', 'Step Time': '00:01:00.000',
                 'Current': '-10', 'Voltage': '4.0'}
        boundary = initial_boundary(first, -10., 4.)
        self.assertAlmostEqual(boundary['charge_ah'], -1/6)
        t = np.array([12., 22., 82.])
        q = -10 * (60 + t - t[0]) / 3600
        model = dict(c20_discharge_capacity_ah=5., tau_s=30.,
                     ocv_v=(3 + SOC).tolist(), r0_ohm=[.01]*len(SOC), r1_ohm=.02)
        full_t = np.r_[t[0]-60, t]
        rc = .02*filtered_current(full_t, np.full((4, 1), -10.), 30., 'right_hold')[1:, 0]
        expected = 3 + (1 + q/5) - .1 + rc
        trace = dict(time=t.copy(), current=np.full(3, -10.), ah=q,
                     voltage=expected.copy(), source_sha256='synthetic',
                     current_interpolation='right_hold', initial_boundary=boundary,
                     csv_source='synthetic', csv_sha256='synthetic')
        metrics, voltage = predict(model, trace)
        np.testing.assert_allclose(voltage, expected, atol=1e-14)
        np.testing.assert_array_equal(trace['time'], t)
        np.testing.assert_array_equal(trace['voltage'], expected)
        self.assertLess(metrics['voltage_rmse_v'], 1e-14)

    def test_pause_does_not_discharge_or_create_polarization(self):
        b = initial_boundary({'Status': 'PAU', 'Step Time': '00:00:10.000',
                              'Current': '0', 'Voltage': '4.2'}, 0., 4.2)
        self.assertEqual(b['charge_ah'], 0.)
        self.assertEqual(b['elapsed_cc_s'], 0.)

    def test_unknown_charge_boundary_and_mismatched_duplicate_are_rejected(self):
        first = {'Status': 'CHA', 'Step Time': '00:01:00.000',
                 'Current': '5', 'Voltage': '4.0'}
        with self.assertRaisesRegex(ValueError, 'Unqualified'):
            initial_boundary(first, 5., 4.)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            initial_boundary(first, 4., 4.)

    def test_publisher_print_precision_is_honored_without_fitted_offset(self):
        first = {'Status': 'DCH', 'Step Time': '00:01:00.008',
                 'Current': '-2.5004', 'Voltage': '4.1234'}
        b = initial_boundary(first, -2.50044, 4.12343)
        self.assertAlmostEqual(b['charge_ah'], -2.50044*60.008/3600)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            initial_boundary(first, -2.5006, 4.12343)

    def test_publisher_mat_omitted_row_matches_by_clock_and_values(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'raw.csv'
            p.write_text('Time Stamp,Prog Time,Step Time,Current,Voltage,Status\n'
                         ',,,,,\n'+''.join(f'x,00:00:0{k}.000,00:00:0{k}.000,-{k}.0000,{4-k*.01:.4f},TABLE\n' for k in range(5)))
            trace=dict(time=np.array([0.,1.,2.]),current=np.array([-1.,-2.,-3.]),voltage=np.array([3.99,3.98,3.97]))
            row,index=csv_boundary_row(p,trace)
            self.assertEqual(index,1)
            self.assertEqual(row['Step Time'],'00:00:01.000')
            trace['time']=np.array([0.,1.2,2.])
            with self.assertRaisesRegex(ValueError,'No matching'):
                csv_boundary_row(p,trace)


if __name__ == '__main__':
    unittest.main()
