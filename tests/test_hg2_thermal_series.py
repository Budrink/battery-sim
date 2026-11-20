import unittest
import numpy as np
from scripts.hg2.thermal_series import select_window, bath_seed


class ThermalSelectionTests(unittest.TestCase):
    def test_resume_preserves_separate_learned_bath_seeds(self):
        self.assertEqual(bath_seed({'25': 15.5, '40': 16.6}, [25, 40]), {25: 15.5, 40: 16.6})
        self.assertEqual(bath_seed(11., [25, 40]), {25: 11., 40: 11.})

    def setUp(self):
        t = np.arange(0., 24001., 30.)
        current = np.where(t < 12000., 1., -3.)
        self.cell = np.c_[t, current, np.full_like(t, 25.)]
        self.pool = np.c_[t, np.full_like(t, 25.)]

    def test_selection_independent_of_observed_temperature(self):
        a, _ = select_window(self.cell, self.pool, 25, 1., 3.)
        changed = self.cell.copy()
        changed[:, 2] = np.linspace(1., 100., len(changed))
        b, _ = select_window(changed, self.pool, 25, 1., 3.)
        np.testing.assert_array_equal(a[:, :2], b[:, :2])

    def test_distinguish_charge_and_discharge_protocols(self):
        select_window(self.cell, self.pool, 25, 1., 3.)
        with self.assertRaises(ValueError):
            select_window(self.cell, self.pool, 25, 3., 3.)

    def test_no_interpolation_through_missing_bath_history(self):
        missing = self.pool[(self.pool[:, 0] < 12000) | (self.pool[:, 0] > 12500)]
        with self.assertRaises(ValueError):
            select_window(self.cell, missing, 25, 1., 3.)

    def test_room_temperature_checkup_not_selected_as_40c_operation(self):
        with self.assertRaises(ValueError):
            select_window(self.cell, self.pool, 40, 1., 3.)

    def test_operation_only_after_fit_is_rejected(self):
        unexcited = self.cell.copy()
        unexcited[:, 1] = 0.
        unexcited[-20:-10, 1] = 1.
        unexcited[-10:, 1] = -3.
        with self.assertRaises(ValueError):
            select_window(unexcited, self.pool, 25, 1., 3.)


if __name__ == '__main__':
    unittest.main()
