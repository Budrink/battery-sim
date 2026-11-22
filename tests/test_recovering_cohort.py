import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit
from scripts.battery_models.recovering_cohort import Cohort
from scripts.battery_models.thermal_maturation import Simulator


class RecoveringCohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory();cls.solver=Cohort(Path(cls.folder.name)/'new')
        cls.old=Simulator(Path(cls.folder.name)/'old',shared_calendar_feedback=True,thermal_recovery=True)
    @classmethod
    def tearDownClass(cls):cls.folder.cleanup()
    def parameters(self):
        p=np.zeros(35);p[:6]=[-3.,1.,-7.,2.,-3.,np.log(3.)];p[22]=2.;p[23]=.7;p[24]=.4;p[31]=1.7
        return p
    def test_zero_maturation_is_legacy_law(self):
        p=self.parameters();dt=np.array([.1,1.,4.,30.]);q=np.array([.001,.02,.1,0.]);cal=np.array([.0001,.002,.01,0.]);fix=np.array([1.,2.,.3,1.]);rec=np.array([1.,3.,.7,2.])
        actual=self.solver.integrate(p,dt,q,cal,fix,rec,rate=0.,tolerance=1e-10)
        old=self.old.integrate(p,dt,q,cal,1e-10,fixation_multiplier=fix,recovery_multiplier=rec)
        for key in old:np.testing.assert_allclose(actual[key],old[key],atol=1e-12,rtol=1e-10)
        np.testing.assert_array_equal(actual['mature'],np.zeros(5))
    def test_variable_boundaries_match_independent_three_state_ode(self):
        p=self.parameters();dt=[.1,1.,5.,20.];charges=[.01,.02,.01,0.];calendars=[.001,.002,.001,0.]
        fixes=[1.,2.,.7,1.3];recovers=[1.,.5,2.,3.];rate=.08;a,b,d0=np.exp(p[:3]);f=expit(p[4]);tau=np.exp(p[5]);state=np.zeros(3);expected=[state]
        for h,q,c,fix,rec in zip(dt,charges,calendars,fixes,recovers):
            def rhs(t,y):
                P,Y,O=y;D=P+Y+O;S=P+p[23]*(Y+O)
                g=((a/(D+d0)+b*S**p[31])*q/h+c/h*(1/(D+d0)+np.exp(p[24])*b/a*S**p[31]))*(1-D)
                kf=f/tau*fix;kr=(1-f)/tau*(1-P)**p[22]*rec;km=rate*fix
                kro=(1-f)/(tau+1/rate)*(1-P)**p[22]*rec
                return [kf*(Y+O),g-(kf+kr+km)*Y,km*Y-(kf+kro)*O]
            ref=solve_ivp(rhs,(0,h),state,method='Radau',rtol=1e-10,atol=1e-12);self.assertTrue(ref.success);state=ref.y[:,-1];expected.append(state)
        actual=self.solver.integrate(p,dt,charges,calendars,fixes,recovers,rate=rate,tolerance=1e-10)
        np.testing.assert_allclose(np.c_[actual['persistent'],actual['young'],actual['mature']],expected,atol=2e-9,rtol=2e-8)
        self.assertTrue(np.all(np.diff(actual['persistent'])>=0));self.assertGreaterEqual(actual['available'].min(),0)
        np.testing.assert_allclose(actual['available']+actual['persistent']+actual['labile'],1.,atol=2e-16)
    def test_old_damage_can_recover_without_reversing_permanent_damage(self):
        p=self.parameters();p[22]=0.;dt=np.r_[1.,np.full(100,3.)];q=np.r_[.05,np.zeros(100)]
        result=self.solver.integrate(p,dt,q,np.zeros(101),np.ones(101),np.ones(101),rate=.3,tolerance=1e-10)
        self.assertGreater(result['mature'].max(),0.)
        self.assertLess(result['mature'][-1],1e-4*result['mature'].max())
        self.assertTrue(np.all(np.diff(result['persistent'])>=0))
        self.assertGreater(result['available'][-1],result['available'][1])
