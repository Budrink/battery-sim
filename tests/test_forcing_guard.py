"""Numerical eligibility must not depend on measured capacity targets."""
import copy
import unittest
import numpy as np

from battery_models.forcing_guard import check, NumericalQualificationError


class Simulator:
    def history(self, parameters, case, profile, tolerance):
        persistent = np.array([0., .1, .2]) + case.get('error', 0.)
        available = 1 - persistent
        if case.get('bad_ledger'):
            available += .01
        return dict(persistent=persistent, labile=np.zeros(3), available=available)


class Observer:
    def coordinates(self, parameters, case, state, positions):
        return state['available'][positions]

    def cutoff(self, case, index, coordinates):
        return dict(capacity_ah=coordinates, event=case.get('event', 'voltage'))


class ForcingGuardTests(unittest.TestCase):
    def setUp(self):
        self.coarse = dict(edges=np.array([0., 1., 2.]), observations=dict(rows=[
            dict(reference='a', repeat=0, capacity_ah=999.),
            dict(reference='a', repeat=1, capacity_ah=-999.)]),
            repeat_rows={'a': dict(first_day=1., second_day=2.)})
        self.fine = copy.deepcopy(self.coarse)

    def check(self):
        return check(Simulator(), Observer(), {}, {'cell': self.coarse}, {'cell': self.fine}, [])

    def test_identical_model_histories_pass_despite_arbitrary_targets(self):
        self.assertEqual(self.check()[0]['grid_max_ah'], 0.)
        self.fine['error'] = .05
        self.assertAlmostEqual(self.check()[0]['grid_max_ah'], .05)

    def test_grid_failure_preserves_diagnostic(self):
        self.fine['error'] = .2
        with self.assertRaises(NumericalQualificationError) as raised:
            self.check()
        self.assertAlmostEqual(raised.exception.report[0]['grid_max_ah'], .2)

    def test_ledger_and_events_are_independent_constraints(self):
        for key, value in [('bad_ledger', True), ('event', 'time')]:
            with self.subTest(key=key):
                self.fine[key] = value
                with self.assertRaises(NumericalQualificationError):
                    self.check()
                del self.fine[key]

    def test_changed_observation_identity_is_refused(self):
        self.fine['observations']['rows'][0]['reference'] = 'other'
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.check()


if __name__ == '__main__':
    unittest.main()
