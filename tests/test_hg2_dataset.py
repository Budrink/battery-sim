"""HG2 observation contract: measured capacity, charge direction, no leakage."""
import unittest
from scripts.hg2.dataset import capacity_observation, pulse_observation, split, CUTOFF_UNIX_S


def capacity_row():
    return dict(cyc_condition='2', cyc_charged='0', timestamp_s='1665624314',
                timestamp_origin='1', num_cycles_checkup='0', v_max_target_V='4.2',
                v_min_target_V='2.5', i_dischg_min_A='-1', i_dischg_cutoff_A='-.15',
                delta_q_dischg_Ah='-2.919366', total_q_chg_sum_Ah='2.91',
                total_q_dischg_sum_Ah='3.70', t_start_degC='24.68', t_end_degC='25.70',
                cap_aged_est_Ah='2.946188', soh_cap='96.412')


class Observations(unittest.TestCase):
    def test_measured_capacity_not_publisher_estimate(self):
        value, reason = capacity_observation(capacity_row())
        self.assertIsNone(reason)
        self.assertEqual(value['capacity_ah'], 2.919366)
        self.assertEqual(value['positive_charge_ah'], 2.91)
        self.assertEqual(value['timestamp_s'], 1665624314)

    def test_exclude_changed_boundary_charge_and_invalid_protocol(self):
        for edit in [dict(cyc_charged='1'), dict(cyc_condition='1'),
                     dict(timestamp_s=str(CUTOFF_UNIX_S)), dict(num_cycles_checkup='24'),
                     dict(i_dischg_cutoff_A='-.3'), dict(delta_q_dischg_Ah='nan'),
                     dict(delta_q_dischg_Ah='2'), dict(t_end_degC='40')]:
            with self.subTest(edit=edit):
                value, reason = capacity_observation(dict(capacity_row(), **edit))
                self.assertIsNone(value)
                self.assertIsNotNone(reason)

    def test_no_waveform_replication_and_milliohm_conversion(self):
        row = dict(timestamp_s='1665640476', timestamp_origin='1', is_rt='1',
                   cyc_charged='1', soc_nom='50', t_avg_degC='25.24',
                   r_ref_10ms_mOhm='18.126', r_ref_1s_mOhm='18.960', seq_nr='0')
        value, reason = pulse_observation(row)
        self.assertIsNone(reason)
        self.assertAlmostEqual(value['resistance_10ms_ohm'], .018126)
        self.assertAlmostEqual(value['resistance_1s_ohm'], .018960)
        for seq in ('1', '60'):
            self.assertIsNone(pulse_observation(dict(row, seq_nr=seq))[0])

    def test_holdout_is_entire_cell_or_condition(self):
        self.assertEqual(split(43, 1), 'fit')
        self.assertEqual(split(43, 2), 'fit')
        self.assertEqual(split(43, 3), 'holdout_cell')
        for parameter in (42, 54):
            for replicate in (1, 2, 3):
                self.assertEqual(split(parameter, replicate), 'holdout_condition')


if __name__ == '__main__':
    unittest.main()
