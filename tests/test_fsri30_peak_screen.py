"""Early shape screening uses observed front bounds, not fabricated events."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibration.objective import evaluation, rejection, primary_shape_constraints, peak_delay_lower_bound


class PeakScreenTests(unittest.TestCase):
    def test_late_rising_maximum_rejected_despite_fast_initial_front(self):
        m=self.metrics(primary_rise_200_600_s=12.,primary_peak_s=None,
            primary_peak_delay_lower_bound_s=40.,experiment_primary_peak_delay_s=15.)
        self.assertEqual(rejection(m,self.target),'primary_peak_build_up_too_long')
        self.assertGreater(evaluation(m,self.target)['constraint_observations']['primary'],0.)

    def test_early_maximum_not_relabelled_late_while_cooling(self):
        self.assertEqual(peak_delay_lower_bound([1760,1780,1840],[200,900,650],1764),16.)
        self.assertEqual(peak_delay_lower_bound([1760,1780,1840],[200,650,900],1764),76.)
        self.assertIsNone(peak_delay_lower_bound([1760,1780],[200,500],1764))
        m=self.metrics(primary_rise_200_600_s=12.,primary_peak_delay_lower_bound_s=16.,
            experiment_primary_peak_delay_s=15.)
        self.assertIsNone(rejection(m,self.target))

    target=dict(primary_s=1764.,secondary_s=2140.)

    def metrics(self, **updates):
        m=dict(last_s=2015.,T5_proxy_c=580.,T5_exp_c=620.,
            vent_onset_c=130.,first_400_s=1764.,secondary_proxy_400_s=None,
            sustained_temperature_divergence=False,warmup_max_abs_k=5.,
            experiment_rise_200_600_s=9.9,primary_rise_200_600_s=None,
            primary_rise_lower_bound_s=None)
        m.update(updates)
        return m

    def test_completed_wide_front_rejected_without_cooling_failure(self):
        m=self.metrics(primary_rise_200_600_s=37.3)
        self.assertEqual(rejection(m,self.target),'primary_front_too_wide')
        ev=evaluation(m,self.target)
        self.assertTrue(ev['trainable'])
        self.assertGreater(ev['constraint_observations']['primary'],0.)
        self.assertNotIn('secondary',ev['constraint_observations'])

    def test_unfinished_front_can_prove_failure_but_not_success(self):
        m=self.metrics(primary_rise_lower_bound_s=25.)
        self.assertEqual(rejection(m,self.target),'primary_front_too_wide')
        ev=evaluation(m,self.target)
        self.assertIsNone(ev['primary_rise_200_600_s'])
        self.assertEqual(ev['primary_rise_lower_bound_s'],25.)
        m['primary_rise_lower_bound_s']=15.
        self.assertEqual(primary_shape_constraints(m),{})
        self.assertIsNone(rejection(m,self.target))

    def test_unknown_front_is_not_failed(self):
        self.assertEqual(primary_shape_constraints(self.metrics()),{})

    def test_short_front_and_amplitude_difference_allowed(self):
        m=self.metrics(primary_rise_200_600_s=16.,T5_proxy_c=1100.,T5_exp_c=800.)
        self.assertIsNone(rejection(m,self.target))

    def test_historical_complete_bad_shape_not_promoted(self):
        m=self.metrics(last_s=3000.,secondary_proxy_400_s=2140.,primary_rise_200_600_s=37.)
        ev=evaluation(m,self.target,completed=True)
        self.assertTrue(ev['trainable'])
        self.assertFalse(ev['burst_screen_passed'])
        self.assertIsNone(ev['objective'])

    def test_confirmed_late_peak_rejected(self):
        m=self.metrics(primary_rise_200_600_s=10.,primary_peak_s=1895.,experiment_primary_peak_s=1779.)
        self.assertEqual(rejection(m,self.target),'primary_peak_more_than_100s_off')

    def test_wide_front_and_late_hump_observed_before_pruning(self):
        m=self.metrics(last_s=1810.,primary_rise_200_600_s=37.,
            primary_peak_delay_lower_bound_s=40.,experiment_primary_peak_delay_s=15.,
            sustained_temperature_divergence=True)
        self.assertIsNone(rejection(m,self.target))
        self.assertGreater(evaluation(m,self.target)['constraint_observations']['primary'],0.)
        m['last_s']=1920.
        self.assertIsNone(rejection(m,self.target))  # no resolved descent yet
        m['primary_peak_s']=1855.
        self.assertEqual(rejection(m,self.target),'primary_front_too_wide')

    def test_even_fast_descent_gets_150_seconds(self):
        m=self.metrics(last_s=1840.,primary_peak_s=1780.,primary_rise_200_600_s=30.)
        self.assertIsNone(rejection(m,self.target))
        m['last_s']=1914.
        self.assertEqual(rejection(m,self.target),'primary_front_too_wide')

    def test_unfinished_burst_has_finite_observation_window(self):
        m=self.metrics(last_s=1910.,first_400_s=None,primary_start_200_s=1760.,
            primary_rise_lower_bound_s=150.)
        self.assertIsNone(rejection(m,self.target))
        m['last_s']=2010.
        self.assertEqual(rejection(m,self.target),'primary_front_too_wide')

    def test_primary_timing_drift_is_not_a_shape_improvement(self):
        m=self.metrics(first_400_s=1720.,last_s=1770.,primary_rise_200_600_s=10.)
        self.assertIsNone(rejection(m,self.target))
        self.assertGreater(evaluation(m,self.target)['violations']['primary_timing'],1.)
        m.update(last_s=1900.,primary_peak_s=1740.)
        self.assertEqual(rejection(m,self.target),'primary_more_than_30s_off')

    def test_bayes_fits_onset_separately_from_width(self):
        from calibration.multistart import propose_multistart
        from calibration.model import SPACE
        ev=evaluation(self.metrics(primary_rise_200_600_s=37.),self.target)
        row=dict(x=[.5]*len(SPACE),source='test',**ev)
        _,info=propose_multistart([row],seed=42,pool_size=32)
        self.assertEqual(info['refinement_stage'],'primary')
        self.assertEqual(info['constraints']['primary_onset']['samples'],1)

if __name__=='__main__': unittest.main()
