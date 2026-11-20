"""Boundary/causality checks for sequential HG2 identification stages."""
import unittest
import numpy as np
from scripts.hg2.model import calendar_group
from scripts.hg2.resistance_aging import design,predict as resistance
from scripts.hg2.calendar_aging import predict as calendar
from scripts.hg2.profile_aging import base_hazard,predict as profile_predict
from scripts.hg2.analytic_aging import features,response

CFG=dict(age_temp='25',age_type='2',age_soc='50',I_chg_max_cyc_A='1',I_dischg_max_cyc_A='-1',V_min_cyc_V='2.5',V_max_cyc_V='4.2',age_profile='2')


class StageChecks(unittest.TestCase):
    def test_new_temperatures_not_aliased_to_warm_calendar_groups(self):
        self.assertIsNone(calendar_group(dict(CFG,age_temp='0')))
        self.assertIsNone(calendar_group(dict(CFG,age_type='1',age_soc='100')))
        self.assertEqual(calendar_group(CFG),0)

    def test_resistance_uses_previous_not_future_capacity(self):
        c=dict(time=np.array([0,10,20]),pulse_time=np.array([0,5,15,20]),capacity=np.array([3.,2.7,2.4]),initial_capacity=3.,
               pulse_temperature_c=np.full(4,25.),initial_pulse_temperature_c=25.,initial_resistance=.02,initial_resistance_1s=.03)
        m=dict(kind='10ms',degree=2,parameters=[.3,2.4,0.])
        a=resistance(m,c);changed=dict(c,capacity=np.array([3.,2.7,1.]))
        np.testing.assert_array_equal(resistance(m,changed)[:3],a[:3])
        self.assertEqual(a[0],.02)
        self.assertTrue(np.all(np.diff(a)>=0))

    def test_calendar_accounts_for_checkup_charge_and_keeps_inventory_finite(self):
        c=dict(configuration=CFG,days=np.array([0.,1.,100.,1000.]),nominal_charges=np.array([0.,1.,10.,100.]))
        for family in ('linear','log','power'):
            m=dict(family=family,parameters=[-8.,0,0,0,0,0,np.log(100.),.6],epsilon=.00025)
            r=calendar(m,c)
            self.assertEqual(r[0],1.)
            self.assertTrue(np.all(np.diff(r)<=0));self.assertTrue(np.all(r>0))
            without=calendar(m,dict(c,nominal_charges=np.zeros(4)))
            np.testing.assert_allclose(r/without,np.exp(-.00025*c['nominal_charges']))

    def test_profile_hazard_increments_telescope_at_constant_stress(self):
        q=np.array([0.,10.,50.,200.]);p=np.zeros(28);p[12]=np.log(900);p[24]=-1.;p[-1]=np.log(200)
        m=dict(parameters=p.tolist(),interactions=True)
        c=dict(configuration=CFG,nominal_charges=q)
        exposure=dict(charge_a=[1.]*3,discharge_a=[1.]*3)
        h=base_hazard(c,exposure,m)
        direct=response(p,features(dict(CFG,V_min_cyc_V='3.3')),q,'log_power')
        np.testing.assert_allclose(np.exp(-h),direct,atol=1e-14)
        self.assertTrue(np.all(np.diff(h)>=0))
        c['base_hazard'],c['hazard_terms']=base_hazard(c,exposure,m,True)
        for family in ('amplitude','clock'):
            frozen=dict(family=family,degree=1,parameters=[0.])
            np.testing.assert_allclose(profile_predict(frozen,c),direct,atol=1e-14)
            accelerated=profile_predict(dict(frozen,parameters=[.2]),c)
            self.assertTrue(np.all(np.diff(accelerated)<=0))
            self.assertTrue(np.all(accelerated<=direct))

if __name__=='__main__':unittest.main()
