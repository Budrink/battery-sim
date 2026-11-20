"""Constraints on conditional HG2 response search, independent of real outcomes."""
import unittest
import numpy as np
from scripts.hg2.response import FAMILIES, parameters, retention, residual, features

PRIOR=dict(charge_degradation_per_nominal_charge=.000244624263145,
           calendar_hazard_per_day=dict(a=.00013,b=.00024,c=.00016,d=.00046))
CFG=dict(age_temp='25',age_type='2',I_chg_max_cyc_A='1',I_dischg_max_cyc_A='-1',
         V_max_cyc_V='4.2',V_min_cyc_V='2.5')


def case():
    return dict(configuration=CFG,group=0,split='fit',days=np.linspace(0,400,25),
                nominal_charges=np.linspace(0,2000,25),initial_capacity=3.,capacity=np.full(25,3.))


class ResponseConstraints(unittest.TestCase):
    def test_inventory_monotone_bounded_and_origin_exact(self):
        rng=np.random.default_rng(20)
        for family in FAMILIES:
            p,lo,hi=parameters(family,PRIOR)
            for _ in range(30):
                x=rng.uniform(lo,hi);c=case()
                h=retention(x,family,c)
                self.assertEqual(h[0],1.)
                self.assertTrue(np.all(np.isfinite(h)))
                self.assertTrue(np.all((h>=0)&(h<=1)))
                self.assertTrue(np.all(np.diff(h)<=0))

    def test_fresh_charge_is_small_even_at_extreme_stress(self):
        for family in FAMILIES:
            _,lo,hi=parameters(family,PRIOR)
            # All admissible electrical coefficients at maximum, calendar time zero.
            p=hi.copy();c=case();c.update(days=np.array([0.,0.]),nominal_charges=np.array([0.,1.]))
            if family not in ('constant','stress'):p[24]=hi[24]
            self.assertLessEqual(1-retention(p,family,c)[1],.001+1e-12)

    def test_holdout_and_chronological_tail_never_enter_selection_fit(self):
        for family in FAMILIES:
            p,_,_=parameters(family,PRIOR);c=case()
            ref=residual(p,family,[c],prefix=True)
            changed=dict(c,capacity=c['capacity'].copy())
            end=max(3,int(np.ceil(len(c['days'])*.7)));changed['capacity'][end:]=1e6
            holdout=dict(c,split='holdout_condition',capacity=np.full(25,1e6))
            np.testing.assert_array_equal(ref,residual(p,family,[changed,holdout],prefix=True))

    def test_seed_keeps_previous_constant_solution(self):
        c=case();a,_,_=parameters('constant',PRIOR);b,_,_=parameters('stress',PRIOR)
        np.testing.assert_allclose(retention(a,'constant',c),retention(b,'stress',c),rtol=1e-14)

    def test_interval_integration_preserves_constant_exposure_and_causality(self):
        for family in FAMILIES:
            p,_,_=parameters(family,PRIOR);c=case()
            expected=retention(p,family,c)
            f=np.tile(features(CFG),(len(c['days']),1))
            c.update(interval_exposure=True,stress_features=f,operation_fraction=np.ones(len(f)),
                     checkup_features=features(CFG))
            before=retention(p,family,c)
            np.testing.assert_allclose(before,expected,rtol=1e-14)
            c['stress_features'][15:,1]=10.
            c['operation_fraction'][15:]=.1
            changed=retention(p,family,c)
            np.testing.assert_array_equal(changed[:15],before[:15])
            self.assertTrue(np.all(np.diff(changed)<=0))

if __name__=='__main__': unittest.main()
