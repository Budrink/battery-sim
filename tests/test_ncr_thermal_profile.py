"""Export must retain numerical and experimental evidence independently."""
import json
from pathlib import Path
import tempfile
import unittest

from battery_models.ncr_thermal_profile import export
from battery_models.sources import digest, save


class ThermalProfileExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run, self.numerical, self.transfer = [self.root / k for k in ('run', 'numerical', 'transfer')]
        for path in (self.run, self.numerical, self.transfer, self.run / 'source'):
            path.mkdir(exist_ok=True)
        frozen = self.run / 'frozen-candidate.json'
        save(frozen, dict(parameters=[0.] * 25))
        save(self.run / 'plan.json', dict(fit=['fit'], inputs='coarse'))
        save(self.transfer / 'plan.json', dict(cells=['other'], inputs='coarse', profile_sha256=digest(frozen)))
        self.checks = dict(profile_sha256=digest(frozen), coarse='coarse', cells=[
            dict(cell=str(i), capacity_grid_max_ah=.02, capacity_tolerance_max_ah=1e-8,
                 cutoff_events_equal=True, persistent_monotone=True, minimum_stock=0., stock_residual=0.)
            for i in range(6)])
        save(self.numerical / 'report.json', self.checks)
        for folder, cell, errors in [(self.run, 'fit', [.12, -.12]), (self.transfer, 'other', [.3, -.1])]:
            save(folder / 'report.json', [dict(cell=cell, predictions=[dict(repeat=1, error_ah=e) for e in errors])])

    def export(self, **kwargs):
        return export(self.run, self.numerical, self.transfer, self.root / 'profile.json', **kwargs)

    def test_explicit_budget_does_not_turn_experimental_failure_into_acceptance(self):
        with self.assertRaisesRegex(ValueError, 'Numerical qualification failed'):
            self.export()
        profile = self.export(forcing_error_budget_ah=.1)
        self.assertEqual(profile['evidence']['forcing_error_budget_ah'], .1)
        self.assertEqual(profile['evidence']['maximum_forcing_grid_error_ah'], .02)
        self.assertFalse(profile['evidence']['experimental_transfer_accepted'])
        self.assertFalse(profile['native_installed'])
        self.assertAlmostEqual(profile['metrics']['withheld_second_repeats']['rmse_ah'], .12)
        self.assertEqual(profile['metrics']['other_physical_cells']['per_cell'][0]['max_abs_ah'], .3)
        self.assertEqual(profile['qualification'], 'candidate')
        with self.assertRaises(FileExistsError):
            self.export(forcing_error_budget_ah=.1)

    def test_changed_coefficients_invalidate_previous_checks(self):
        save(self.run / 'frozen-candidate.json', dict(parameters=[1.] * 25))
        with self.assertRaisesRegex(ValueError, 'exactly the exported coefficients'):
            self.export(forcing_error_budget_ah=.1)

    def test_budget_cannot_bypass_ledger_or_nonfinite_failure(self):
        for key, value in [('stock_residual', 1e-5), ('capacity_grid_max_ah', float('nan')),
                           ('persistent_monotone', False), ('cutoff_events_equal', False)]:
            with self.subTest(key=key):
                original = self.checks['cells'][0][key]
                self.checks['cells'][0][key] = value
                # Simulate corrupt external evidence, bypassing our strict writer.
                (self.numerical / 'report.json').write_text(json.dumps(self.checks))
                with self.assertRaises(ValueError):
                    self.export(forcing_error_budget_ah=.1)
                self.checks['cells'][0][key] = original


if __name__ == '__main__':
    unittest.main()
