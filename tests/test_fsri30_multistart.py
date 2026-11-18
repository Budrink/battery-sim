"""Search-policy regressions; these do not certify the physical calibration."""
import copy
import json
import math
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from calibration.model import SPACE, in_region
from calibration.multistart import propose_multistart, select_anchors, shoulder_prefix_loss, anchor_rank


def observation(value, source, **gates):
    return dict(x=[value]*len(SPACE), source=source, complete=False, objective=None,
                constraint_observations=gates, timing_errors_s={})


def shoulder(value=.5, source="shoulder", thermal=2.):
    row=observation(value, source, warmup=-.6, vent=-.5, primary=-.2,
                    secondary=-.3, thermal=thermal)
    row.update(timing_errors_s={"primary":80., "secondary":-70.},
               primary_rise_200_600_s=40., experiment_rise_200_600_s=10.)
    return row


class MultiStartTests(unittest.TestCase):
    def setUp(self):
        self.bounds=(np.zeros(len(SPACE)), np.ones(len(SPACE)))

    def test_best_observed_cascade_precedes_good_cooling(self):
        good=shoulder()
        missing=observation(.3,"missing",warmup=-.9,vent=-.9,primary=-.8,thermal=-1.)
        failed=observation(.7,"failed",warmup=-.9,vent=-.9,primary=-.8,secondary=1.,thermal=-1.)
        anchors=select_anchors([failed,missing,good],self.bounds)
        self.assertEqual(anchors[0]["source"],"shoulder")
        self.assertEqual(anchors[1]["source"],"failed")
        self.assertIsNone(shoulder_prefix_loss(missing))

    def test_distinct_anchors_and_region(self):
        rows=[shoulder(.3,"a"),shoulder(.3,"duplicate"),shoulder(.4,"b"),
              shoulder(.5,"c"),shoulder(.6,"d"),shoulder(.9,"outside")]
        bounds=(np.full(len(SPACE),.2),np.full(len(SPACE),.8))
        self.assertEqual([r['source'] for r in select_anchors(rows,bounds)],['a','b','c','d'])

    def test_all_slices_train_constraints_no_sensitivity_restart(self):
        rows=[shoulder()]
        for i in range(6):
            row=observation(.35+i*.02,str(i),warmup=-.5,vent=-.7,primary=.4+i*.1)
            row['x'][4]=.8 # R3 differs: old same-slice filter discarded this evidence.
            rows.append(row)
        before=copy.deepcopy(rows)
        point,info=propose_multistart(rows,seed=4,pool_size=128)
        self.assertEqual(rows,before)
        self.assertEqual(info['method'],'multistart-constrained-gp')
        self.assertNotEqual(info['proposal_kind'],'one-parameter-sensitivity')
        self.assertEqual(info['constraints']['primary']['samples'],7)
        self.assertEqual(info['constraints']['secondary']['samples'],1)
        self.assertEqual(info['target_observations'],1)
        self.assertEqual(len(info['anchor_sources']),4)
        self.assertEqual(info['frozen_parameters'],[])
        self.assertGreater(np.count_nonzero(np.abs(point-.5)>1e-6),1)

    def test_deterministic_bounded_proposal_excludes_outside_history(self):
        rows=[shoulder(.5),shoulder(.52,'other'),shoulder(.1,'outside')]
        bounds=(np.full(len(SPACE),.45),np.full(len(SPACE),.55))
        a,ia=propose_multistart(rows,seed=7,pool_size=64,bounds=bounds)
        b,ib=propose_multistart(rows,seed=7,pool_size=64,bounds=bounds)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(ia,ib)
        self.assertEqual(ia['observations'],2)
        self.assertTrue(in_region(a,bounds))
        self.assertTrue(np.all(np.isfinite(a)))
        self.assertGreater(ia['acquisition_value'],0.)

    def test_unobserved_future_is_not_trained_as_success(self):
        row=observation(.5,'primary-only',warmup=-.5,vent=-.5,primary=-.2)
        _,info=propose_multistart([row],seed=4,pool_size=64)
        self.assertEqual(info['refinement_stage'],'secondary')
        self.assertEqual(info['target_observations'],0)
        self.assertNotIn('secondary',info['constraints'])
        self.assertEqual(info['proposal_kind'],'observed-gate-uncertainty')
        self.assertTrue(math.isinf(anchor_rank(row)[1]))
        self.assertIsNone(info['anchor_ranks'][0][1])
        json.dumps(info, allow_nan=False)

    def test_censored_replay_to_gp_proposal_is_strict_json(self):
        rows = [observation(.4+i*.03, str(i), warmup=-.6, vent=-.5,
                            primary=-.1, thermal=3.+i*.1) for i in range(4)]
        before = copy.deepcopy(rows)
        point, info = propose_multistart(rows, seed=20261115, pool_size=128)
        payload = json.loads(json.dumps(dict(x=point.tolist(), acquisition=info), allow_nan=False))
        self.assertEqual(rows, before)
        self.assertEqual(info['target_observations'], 0)
        self.assertNotIn('secondary', info['constraints'])
        self.assertEqual(len(payload['acquisition']['anchor_ranks']), 4)
        self.assertTrue(all(r[1] is None for r in payload['acquisition']['anchor_ranks']))

    def test_prefix_timing_and_rise_are_not_replaced_by_shoulder_only(self):
        row=shoulder()
        earlier=copy.deepcopy(row);earlier['timing_errors_s']['primary']=10.
        sharper=copy.deepcopy(row);sharper['primary_rise_200_600_s']=10.
        self.assertLess(shoulder_prefix_loss(earlier),shoulder_prefix_loss(row))
        self.assertLess(shoulder_prefix_loss(sharper),shoulder_prefix_loss(row))
        del row['timing_errors_s']['secondary']
        self.assertIsNone(shoulder_prefix_loss(row))

    def test_full_objective_still_uses_thermal_constraint(self):
        row=shoulder(thermal=-.5)
        row.update(complete=True,constraint=0.,objective=5.)
        _,info=propose_multistart([row],seed=4,pool_size=64)
        self.assertEqual(info['target'],'full-trajectory-objective')
        self.assertIn('thermal',info['constraints'])
        self.assertEqual(info['feasible_completed'],1)

    def test_empty_history_is_rejected_not_silently_reseeded(self):
        with self.assertRaises(ValueError):
            propose_multistart([],seed=4,pool_size=64)


if __name__ == '__main__':
    unittest.main()
