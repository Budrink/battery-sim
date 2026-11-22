import unittest
import numpy as np
from battery_models.adaptive_forcing import accumulate_variation, refine_edges, preserve_boundary


class AdaptiveForcingTest(unittest.TestCase):
    def test_quiet_keeps_coarse_grid(self):
        keep = np.array([1, 0, 0, 1, 0, 0, 1], bool)
        actual, report = refine_edges(keep, np.zeros((6, 3)))
        np.testing.assert_array_equal(actual, keep)
        self.assertEqual(report['unresolved_finest_intervals'], 0)

    def test_short_pulse_not_hidden_by_equal_endpoints(self):
        variation = accumulate_variation(np.arange(5.), np.array([0., 1.1, 1.2, 4.]),
                                         np.array([[0.], [3.], [0.], [0.]]), [1.])
        actual, report = refine_edges([1, 0, 0, 0, 1], variation)
        np.testing.assert_array_equal(actual, [1, 1, 1, 0, 1])
        self.assertEqual(report['unresolved_finest_intervals'], 1)
        self.assertEqual(report['maximum_finest_variation'], 6.)

    def test_slow_ramp_accumulates_change(self):
        actual, report = refine_edges([1, 0, 0, 0, 1], np.full((4, 1), .4))
        np.testing.assert_array_equal(actual, [1, 0, 1, 0, 1])
        self.assertEqual(report['unresolved_finest_intervals'], 0)

    def test_distinct_channels_and_polarity(self):
        variation = accumulate_variation(np.arange(4.), np.arange(4.),
                                         np.array([[1., 0.], [-1., 0.], [-1., 2.], [-1., 2.]]), [1., 1.])
        actual, _ = refine_edges([1, 0, 0, 1], variation)
        np.testing.assert_array_equal(actual, [1, 1, 1, 1])

    def test_preserve_boundaries_and_integral_aggregation(self):
        edges = np.arange(7.)
        keep = np.array([1, 0, 0, 1, 0, 0, 1], bool)
        preserve_boundary(keep, edges, 4.5)
        actual, _ = refine_edges(keep, np.array([[0], [2], [0], [0], [0], [0]]))
        self.assertTrue(np.all(actual[keep]))
        dose = np.array([1., 2., 3., 4., 5., 6.])
        aggregate = np.add.reduceat(dose, np.flatnonzero(actual)[:-1])
        self.assertEqual(aggregate.sum(), dose.sum())

    def test_bad_data_rejected(self):
        with self.assertRaises(ValueError):
            accumulate_variation([0., 1.], [0., 1.], [[0.], [1.]], [0.])
        with self.assertRaises(ValueError):
            refine_edges([1, 1], [[np.nan]])


if __name__ == '__main__':
    unittest.main()
