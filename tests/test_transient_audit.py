import unittest
import numpy as np
from scripts.battery_models.transient_audit import partitions, summary


class TransientAuditTests(unittest.TestCase):
    def test_partitions_retain_switches_and_all_error(self):
        time = np.array([0., 1., 1., 1.5, 3., 12., 20.])
        current = np.array([0., 0., -10., -10., -10., -10., 0.])
        soc = np.array([1., 1., .9, .8, .1, .09, .08])
        temporal, charge, age = partitions(time, current, soc)
        error = np.arange(7.)
        for family in (temporal, charge):
            np.testing.assert_array_equal(sum(family.values()), np.ones(7))
            self.assertEqual(sum(summary(error, m)['squared_error_sum_v2'] for m in family.values()), float(error@error))
        self.assertTrue(np.isinf(age[0]))
        self.assertTrue(temporal['switch_row'][2])
        self.assertTrue(temporal['within_1s'][3])
        self.assertTrue(temporal['after_10s_or_no_switch'][5])


if __name__ == '__main__':
    unittest.main()
