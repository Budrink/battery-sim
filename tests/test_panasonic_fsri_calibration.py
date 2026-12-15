import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import calibrate_panasonic_fsri_stochastic as campaign


class CompletedReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.probe = self.folder / 'probe'
        self.probe.write_bytes(b'identical native binary')
        self.contract = {'physics': 'frozen'}
        (self.folder / 'contract.json').write_text(json.dumps(self.contract))
        self.state = dict(status='complete', started_from_zero=True, end_s=2.,
                          probe_sha256=campaign.sha(self.probe),
                          contract_sha256=campaign.sha(self.folder / 'contract.json'))
        self.write_state()
        self.write_rows([0., 1., 2.])

    def write_state(self):
        (self.folder / 'status.json').write_text(json.dumps(self.state))

    def write_rows(self, times):
        (self.folder / 'trajectory.jsonl').write_text(''.join(
            json.dumps(dict(time_s=t, batteries={})) + '\n' for t in times))

    def assess(self):
        return campaign.completed_replay(self.folder, self.probe, self.contract, 2.)

    @patch.object(campaign, 'features', return_value={'numerical_constraints_passed': True})
    def test_identical_replay_is_reassessed_and_source_untouched(self, features):
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        score, provenance = self.assess()
        features.assert_called_once()
        self.assertTrue(score['completed_full_horizon'])
        self.assertTrue(provenance['same_binary_and_input'])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_changed_binary_requires_fresh_replay(self):
        self.probe.write_bytes(b'new native binary')
        with self.assertRaisesRegex(ValueError, 'different native binary'):
            self.assess()

    def test_changed_input_requires_fresh_replay(self):
        self.contract['physics'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'input or horizon differs'):
            self.assess()

    def test_interrupted_replay_is_not_reused(self):
        self.state['status'] = 'interrupted'
        self.write_state()
        with self.assertRaisesRegex(ValueError, 'completed, full-from-zero'):
            self.assess()

    def test_short_or_unordered_trajectory_is_not_reused(self):
        for times in ([0., 1.], [0., 1., .5, 2.], [1., 2.]):
            with self.subTest(times=times):
                self.write_rows(times)
                with self.assertRaisesRegex(ValueError, 'incomplete|unordered'):
                    self.assess()

    def test_identical_final_publication_is_allowed_but_conflicting_state_is_rejected(self):
        rows = [dict(time_s=0.,wall_s=1.,batteries={'B': {'c': 20.}}),
                dict(time_s=1.,wall_s=2.,batteries={'B': {'c': 25.}}),
                dict(time_s=1.,wall_s=3.,batteries={'B': {'c': 25.}})]
        self.assertEqual(len(campaign.observations(rows)),2)
        rows[-1]['batteries']['B']['c'] = 26.
        with self.assertRaisesRegex(ValueError,'conflicting states'):
            campaign.observations(rows)

    @patch.object(campaign, 'features', return_value={'numerical_constraints_passed': False})
    def test_failed_numerical_constraints_are_not_reused(self, _features):
        with self.assertRaisesRegex(ValueError, 'numerical constraints'):
            self.assess()


if __name__ == '__main__':
    unittest.main()
