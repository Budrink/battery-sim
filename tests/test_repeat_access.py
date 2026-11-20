import copy
import unittest

import numpy as np

from scripts.battery_models.repeat_access_data import schedule,first_prediction,contrast_errors,contrast_residual


class PairedDischarges(unittest.TestCase):
    def source(self):
        pairs=[dict(start_s=10.,end_s=30.,capacity_ah=3.1,temperature_median_c=30.),
               dict(start_s=70.,end_s=90.,capacity_ah=3.,temperature_median_c=31.)]
        return dict(references=[dict(test=1,absolute_day=100.+90/86400,capacity_ah=3.)],
                    tests=[dict(test=1,label='RTP25',start_day=100.,capacity_repeats=pairs)])

    def test_schedule_keeps_original_reference_clock_and_first_prefix(self):
        row=schedule(self.source())[0]
        self.assertEqual(row['second_day'],0.)
        self.assertAlmostEqual(row['first_day'],-60/86400,places=12)
        self.assertEqual(row['first_ah'],3.1)

    def test_second_repeat_must_match_retained_capacity(self):
        source=self.source();source['references'][0]['capacity_ah']=2.9
        with self.assertRaises(ValueError):schedule(source)

    def test_schedule_does_not_filter_on_sign_of_change(self):
        source=self.source();source['tests'][0]['capacity_repeats'][0]['capacity_ah']=2.9
        self.assertEqual(len(schedule(source)),1)

    def test_observation_uses_one_initial_scale_and_distinct_endpoints(self):
        case=dict(positions=np.array([1,3]),first_positions=np.array([0,2]),
                  capacity=np.array([3.,2.4]),first_capacity=np.array([3.1,2.7]))
        result=dict(available=np.array([.93,.9,.81,.72]),prediction=np.array([1.,.8]))
        np.testing.assert_allclose(first_prediction(case,result),[.93/.9,.9])
        np.testing.assert_allclose(contrast_errors(case,result),0.,atol=2e-16)

    def test_prefix_excludes_both_members_of_held_out_pairs(self):
        case=dict(positions=np.array([1,3,5]),first_positions=np.array([0,2,4]),
                  capacity=np.array([3.,2.5,2.]),first_capacity=np.array([3.1,2.7,2.4]))
        result=dict(available=np.array([.93,.9,.81,.75,.7,.6]),prediction=np.array([1.,.75/.9,.6/.9]))
        expected=contrast_residual(case,result,2)
        changed=copy.deepcopy(case);changed['capacity'][2]=.1;changed['first_capacity'][2]=5.
        result2=copy.deepcopy(result);result2['available'][4:]=[.3,.2];result2['prediction'][2]=.2/.9
        np.testing.assert_array_equal(expected,contrast_residual(changed,result2,2))
        np.testing.assert_allclose(contrast_residual(case,result,2,4.),2*expected)


if __name__=='__main__':unittest.main()
