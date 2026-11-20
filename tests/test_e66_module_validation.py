import unittest
from pathlib import Path
import tempfile
import numpy as np

from scripts.battery_models.frozen_e66_module_validation import full_input, prepare


class ModuleValidationTests(unittest.TestCase):
    def test_only_wholly_nan_final_row_may_be_excluded(self):
        raw = dict(t=np.array([0., 1., np.nan]), x=np.array([10., 12., np.nan]))
        valid, excluded = full_input(raw)
        self.assertEqual(excluded, 1)
        np.testing.assert_equal(valid['x'], [10., 12.])
        self.assertTrue(np.isnan(raw['x'][-1]))
        valid, excluded = full_input(dict(t=np.array([0., 1.]), x=np.array([10., 12.])))
        self.assertEqual(excluded, 0)

    def test_no_prefix_substitution_or_partial_row_drop(self):
        for raw in (dict(t=np.array([0., 1., 2.]), x=np.array([10., np.nan, 12.])),
                    dict(t=np.array([0., 1., 2.]), x=np.array([10., 12., np.nan]))):
            with self.assertRaises(ValueError):
                full_input(raw)

    def test_opened_source_cannot_be_redeclared_independent(self):
        profile = Path('examples/calibration/lg-e66-module-response-candidate-v1.json')
        receipts = Path('data/model-registry/validation-plans')
        if not profile.exists():
            self.skipTest('E66 profile absent')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'already exposed'):
                prepare(profile, receipts, Path(tmp)/'must-not-open')


if __name__ == '__main__':
    unittest.main()
