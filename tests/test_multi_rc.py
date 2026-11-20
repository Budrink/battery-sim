import unittest

import numpy as np

from scripts.battery_models.characterization import SOC, filtered_current
from scripts.battery_models.multi_rc import branch_current, evaluate, solve


class MultiRCTests(unittest.TestCase):
    def test_banded_recurrence_matches_scalar_on_irregular_clock(self):
        rng=np.random.default_rng(17)
        t=np.r_[0.,np.cumsum(rng.choice([0.,1e-6,.1,7.,1000.],300))]
        i=rng.normal(0,5,len(t));trace=dict(time=t,current=i)
        for tau in (.3,10.,3000.):
            expected=filtered_current(t,i[:,None],tau,'right_hold')[:,0]
            expected+=-3.*-np.expm1(-60./tau)*np.exp(-t/tau)
            np.testing.assert_allclose(branch_current(trace,tau,-3.,60.),expected,atol=1e-12,rtol=1e-12)

    def test_two_branches_balance_with_initial_energy_and_zero_duration_switch(self):
        t=np.array([0., .01, .01, 1., 10., 100., 1000.])
        i=np.array([-2., -2., 3., 3., 0., -1., 0.])
        trace=dict(time=t,current=i,ah=np.zeros(len(t)),voltage=np.zeros(len(t)))
        branches=[dict(tau_s=1.,resistance_ohm=.01,capacitance_f=100.),
                  dict(tau_s=30.,resistance_ohm=.02,capacitance_f=1500.)]
        model=dict(c20_discharge_capacity_ah=3.,ocv_v=[4.]*len(SOC),r0_ohm=[.01]*len(SOC),rc_branches=branches)
        metrics,v=evaluate(model,trace,-2.,60.)
        expected=4+i*.01
        for b in branches:expected+=b['resistance_ohm']*branch_current(trace,b['tau_s'],-2.,60.)
        np.testing.assert_allclose(v,expected,atol=1e-14)
        self.assertLess(metrics['rc_max_interval_residual_j'],1e-10)
        self.assertGreater(metrics['rc_resistor_heat_j'],0.)
        self.assertAlmostEqual(metrics['rc_work_j'],metrics['rc_resistor_heat_j']+metrics['rc_storage_change_j'],places=10)
        self.assertAlmostEqual(v[2]-v[1],.05,places=12)

    def test_training_recovers_two_resolvable_timescales(self):
        t=np.arange(0.,1801.,1.)
        i=np.where((t//7)%3==0,-3.,np.where((t//31)%2==0,1.,0.))
        ah=np.r_[0.,np.cumsum(i[1:]/3600)]
        trace=dict(time=t,current=i,ah=ah)
        trace['voltage']=3+(1+ah/3)+.01*i+.012*branch_current(trace,1.)+.02*branch_current(trace,30.)
        seed=dict(ocv_v=(3+SOC).tolist(),r0_ohm=[.01]*len(SOC),r1_ohm=.032,c20_discharge_capacity_ah=3.)
        rows=[dict(trace=trace,initial_current_a=0.,initial_elapsed_s=0.,weight=1.,
                   selected=np.ones(len(t),dtype=bool),check=(t//300).astype(int)%5==4)]
        model=solve(rows,seed)
        self.assertEqual([b['tau_s'] for b in model['rc_branches']],[1.,30.])
        metrics,_=evaluate(model,trace)
        self.assertLess(metrics['voltage_rmse_v'],1e-4)
        self.assertNotIn('r1_ohm',model)


if __name__=='__main__':unittest.main()
