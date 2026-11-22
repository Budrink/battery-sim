import tempfile
import unittest
from pathlib import Path

from scripts.battery_models.ncr_frozen_campaign import eligible_cells, summary


class FrozenCampaignTests(unittest.TestCase):
    def test_final_and_missing_histories_are_not_eligible(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('fit.h5','check.h5','final.h5'):
                (root/name).touch()
            policy=dict(files=[dict(path=name+'.h5',role=role) for name,role in
                [('fit','fit'),('check','development_check'),('final','final_validation'),('missing','fit')]])
            self.assertEqual([r['path'] for r in eligible_cells(policy,root)],['fit.h5','check.h5'])

    def test_score_retains_exceedances_and_non_voltage_cutoffs(self):
        result=summary([dict(error_ah=e,event=event) for e,event in
                        [(0.,'voltage_cutoff'),(.09,'voltage_cutoff'),(-.2,'surface_depleted')]])
        self.assertEqual(result['points'],3)
        self.assertEqual(result['within_tolerance'],2)
        self.assertEqual(result['non_voltage_events'],1)
        self.assertEqual(result['max_abs_ah'],.2)
        self.assertIsNone(summary([])['rmse_ah'])
