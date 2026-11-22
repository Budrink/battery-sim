import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

from scripts.battery_models.thermal_maturation import Simulator
from scripts.battery_models.ncr_thermal_inputs import integral_at, counter_times


class ThermalMaturationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=tempfile.TemporaryDirectory()
        cls.solver=Simulator(Path(cls.directory.name)/'kernel')
        cls.common_clock=Simulator(Path(cls.directory.name)/'clock',thermal_recovery=True)
        cls.shared=Simulator(Path(cls.directory.name)/'shared',shared_calendar_feedback=True)
        cls.boundary=Simulator(Path(cls.directory.name)/'boundary',initial_reference_boundary=True)
        cls.complement=Simulator(Path(cls.directory.name)/'complement',thermal_recovery=True,recombination_complement=True)

    @classmethod
    def tearDownClass(cls):cls.directory.cleanup()

    def test_unresolved_stiff_proposal_does_not_return_clipped_state(self):
        from scripts.battery_models.thermal_maturation import IntegrationLimitError
        p=np.array([35.,1.,-7.,2.,-5.,-3.])
        with self.assertRaises(IntegrationLimitError) as caught:
            self.solver.integrate(p,[1.],[1.],[0.])
        self.assertEqual(caught.exception.code,4)

    def test_calendar_and_cycle_match_independent_ode(self):
        p=np.array([-3.,1.,-7.,2.,-5.,-3.])
        dt=np.array([.01,.1,1.,10.]);q=np.array([.001,.01,0.,.1]);cal=np.array([.00001,.001,.002,.03])
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);tau=np.exp(p[5]);y=np.zeros(2);expected=[y]
        for h,c,k in zip(dt,q,cal):
            def rhs(t,y):
                P,L=y;D=P+L
                G=((a/(D+d0)+b*D*D)*c/h+k/h/(D+d0))*(1-D)
                return f*L/tau,G-(f+(1-f)*(1-P)**2)*L/tau
            result=solve_ivp(rhs,(0,h),y,method='Radau',rtol=1e-10,atol=1e-12)
            self.assertTrue(result.success);y=result.y[:,-1];expected.append(y)
        actual=self.solver.integrate(p,dt,q,cal,1e-10)
        np.testing.assert_allclose(np.c_[actual['persistent'],actual['labile']],expected,atol=2e-9,rtol=2e-8)
        self.assertTrue(np.all(np.diff(actual['persistent'])>=0))
        self.assertGreaterEqual(actual['available'].min(),0)
        np.testing.assert_allclose(actual['available']+actual['persistent']+actual['labile'],1,atol=2e-16)

    def test_complementary_recombination_matches_independent_ode(self):
        p=np.zeros(23);p[:6]=[-3.,1.,-7.,2.,-5.,-3.];p[22]=2.7
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);rate=np.exp(-p[5]);thermal=1.7
        def rhs(t,y):
            P,L=y;D=P+L;recover_probability=(1-f)*(1-P)**p[22]
            generation=((a/(D+d0)+b*D*D)*.1+.01/(D+d0))*(1-D)
            fixation=(1-recover_probability)*rate*thermal*L
            recovery=recover_probability*rate*thermal*L
            return [fixation,generation-fixation-recovery]
        ref=solve_ivp(rhs,(0,2),[0.,0.],method='Radau',rtol=1e-10,atol=1e-12,t_eval=np.linspace(0,2,21))
        result=self.complement.integrate(p,np.full(20,.1),np.full(20,.01),np.full(20,.001),1e-10,fixation_multiplier=np.full(20,thermal))
        np.testing.assert_allclose(np.array([result['persistent'],result['labile']]),ref.y,rtol=3e-8,atol=2e-9)
        self.assertGreaterEqual(result['available'].min(),0.)
        self.assertTrue(np.all(np.diff(result['persistent'])>=0))
        np.testing.assert_allclose(result['available']+result['persistent']+result['labile'],1.,atol=2e-16)
        p[22]=0.
        args=(p,[.1,1.,10.],[.01,.1,0.],[.001,.002,0.])
        old=self.common_clock.integrate(*args);new=self.complement.integrate(*args)
        for key in old:np.testing.assert_array_equal(old[key],new[key])
        with self.assertRaisesRegex(ValueError,'recombination law'):
            self.complement.history(p,{},dict(thermal_recovery=True))

    def test_complementary_rest_has_analytic_turnover(self):
        p=np.zeros(23);p[:6]=[-3.,1.,-7.,2.,-2.,np.log(3.)];p[22]=1.
        state=self.complement.integrate(p,[1.,7.],[.02,0.],[0.,0.],1e-10)
        P,L=state['persistent'][1],state['labile'][1];f=expit(p[4])
        remaining=L*np.exp(-7/3);turnover=L-remaining
        expected_P=P+(P+f/(1-f))*np.expm1((1-f)*turnover)
        self.assertAlmostEqual(state['labile'][-1],remaining,places=10)
        self.assertAlmostEqual(state['persistent'][-1],expected_P,places=10)
        self.assertGreaterEqual(state['available'][-1],state['available'][1])
        self.assertLessEqual(state['persistent'][-1]-P,turnover)

    def test_independent_recovery_clock_matches_analytic_rest(self):
        p=np.zeros(23);p[:6]=[-3.,1.,-7.,2.,-2.,np.log(3.)];p[22]=0.
        fix=np.array([1.,1.]);recover=np.array([1.,7.])
        result=self.common_clock.integrate(p,[1.,2.],[.02,0.],[0.,0.],1e-10,fixation_multiplier=fix,recovery_multiplier=recover)
        P,L=result['persistent'][1],result['labile'][1];f=expit(p[4])
        kf=f/3;kr=(1-f)*7/3;remaining=L*np.exp(-2*(kf+kr))
        self.assertAlmostEqual(result['labile'][-1],remaining,places=10)
        self.assertAlmostEqual(result['persistent'][-1],P+kf/(kf+kr)*(L-remaining),places=10)
        legacy=self.common_clock.integrate(p,[1.,2.],[.02,0.],[0.,0.],fixation_multiplier=fix)
        explicit=self.common_clock.integrate(p,[1.,2.],[.02,0.],[0.,0.],fixation_multiplier=fix,recovery_multiplier=fix)
        for key in legacy:np.testing.assert_array_equal(legacy[key],explicit[key])
        for invalid in ([0.,1.],[1.,np.nan],[1.]):
            with self.assertRaises(ValueError):self.common_clock.integrate(p,[1.,2.],[.02,0.],[0.,0.],recovery_multiplier=invalid)

    def test_measured_initial_boundary_does_not_double_count_conditioning(self):
        p=np.array([-3.,1.,-7.,2.,-5.,-3.])
        case=dict(edges=np.array([-2.,-1.,0.,1.]),dt=np.ones(3),repeat_rows=[dict(first_day=-1.)])
        first=self.boundary.integrate_history(p,case,np.array([10.,.1,.1]),np.zeros(3),np.ones(3),1e-10)
        second=self.boundary.integrate_history(p,case,np.array([100.,.1,.1]),np.zeros(3),np.ones(3),1e-10)
        for key in first:np.testing.assert_array_equal(first[key],second[key])
        np.testing.assert_array_equal(first['persistent'][:2],[0.,0.])
        np.testing.assert_array_equal(first['labile'][:2],[0.,0.])
        self.assertGreater(first['persistent'][-1],0.)
        np.testing.assert_allclose(first['available']+first['persistent']+first['labile'],1.,atol=2e-16)
        np.testing.assert_array_equal(case['edges'],[-2.,-1.,0.,1.])
        case['repeat_rows'][0]['first_day']=-.5
        with self.assertRaises(ValueError):self.boundary.integrate_history(p,case,np.ones(3),np.zeros(3),np.ones(3),1e-10)
        with self.assertRaises(ValueError):self.boundary.history(p,{}, {})

    def test_age_structured_precursor_matches_independent_ode(self):
        p=np.zeros(27);p[:6]=[-3.,1.,-7.,2.,-3.,-2.];p[22]=2.;p[23]=1.;p[26]=np.log(3.)
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);rate=np.exp(-p[5]);thermal=2.
        def rhs(t,state):
            P,Y,O=state;D=P+Y+O
            generation=((a/(D+d0)+b*D*D)*.1+.01/(D+d0))*(1-D)
            commit=f*rate*thermal*Y;recover=(1-f)*rate*(1-P-O)**2*Y;complete=thermal*O/3
            return [complete,generation-commit-recover,commit-complete]
        reference=solve_ivp(rhs,(0,10),[0,0,0],method='Radau',rtol=1e-10,atol=1e-12,t_eval=np.arange(11))
        actual=self.solver.integrate(p,np.ones(10),np.full(10,.1),np.full(10,.01),1e-10,fixation_multiplier=np.full(10,thermal))
        np.testing.assert_allclose(np.vstack([actual['persistent'],actual['young'],actual['mature']]),reference.y,atol=2e-9,rtol=2e-8)
        self.assertTrue(np.all(np.diff(actual['persistent']+actual['mature'])>=-1e-14))
        np.testing.assert_allclose(actual['available']+actual['persistent']+actual['young']+actual['mature'],1,atol=3e-16)
        self.assertGreaterEqual(actual['available'].min(),0)

    def test_committed_damage_is_not_recovered_during_rest(self):
        p=np.zeros(27);p[:6]=[-3.,1.,-7.,2.,-3.,-2.];p[22]=2.;p[23]=1.;p[26]=np.log(3.)
        state=self.solver.integrate(p,[1.,20.],[.1,0.],[0.,0.],1e-10)
        self.assertLess(state['young'][2],state['young'][1])
        self.assertGreater(state['persistent'][2],state['persistent'][1])
        self.assertGreaterEqual(state['persistent'][2]+state['mature'][2],state['persistent'][1]+state['mature'][1]-1e-14)

    def test_shared_feedback_matches_independent_ode(self):
        p=np.array([-3.,2.,-7.,2.,-4.,-3.]);a,b,d0=np.exp(p[:3]);f=expit(p[4]);tau=np.exp(p[5])
        def rhs(t,y):
            P,L=y;D=P+L
            G=(a/(D+d0)+b*D*D)*(.1+.01/a)*(1-D)
            return f*L/tau,G-(f+(1-f)*(1-P)**2)*L/tau
        reference=solve_ivp(rhs,(0,10),(0,0),method='Radau',rtol=1e-10,atol=1e-12)
        result=self.shared.integrate(p,[10.],[1.],[.1],1e-10)
        np.testing.assert_allclose([result['persistent'][-1],result['labile'][-1]],reference.y[:,-1],atol=2e-9,rtol=2e-8)

    def test_free_feedback_power_matches_independent_ode_and_legacy(self):
        p=np.zeros(32);p[:6]=[-3.,2.,-7.,2.,-4.,-3.]
        p[22]=2.;p[23]=.7;p[24]=np.log(1.4);p[31]=3.5
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);tau=np.exp(p[5])
        def rhs(t,y):
            P,L=y;D=P+L;feedback=(P+.7*L)**3.5
            generation=((a/(D+d0)+b*feedback)*.1+.01*(1/(D+d0)+1.4*b/a*feedback))*(1-D)
            return [f*L/tau,generation-(f+(1-f)*(1-P)**2)*L/tau]
        reference=solve_ivp(rhs,(0,10),[0,0],method='Radau',rtol=1e-10,atol=1e-12)
        actual=self.shared.integrate(p,[10.],[1.],[.1],1e-10)
        np.testing.assert_allclose([actual['persistent'][-1],actual['labile'][-1]],reference.y[:,-1],atol=2e-9,rtol=2e-8)
        self.assertGreaterEqual(actual['available'].min(),0.)
        p[31]=2.
        legacy=self.shared.integrate(p[:31],[10.],[1.],[.1],1e-10)
        extended=self.shared.integrate(p,[10.],[1.],[.1],1e-10)
        for key in legacy:np.testing.assert_array_equal(legacy[key],extended[key])
        p[31]=.5
        with self.assertRaises(ValueError):self.shared.integrate(p,[1.],[1.],[0.])

    def test_temperature_dependent_fixation_keeps_stock_balance(self):
        p=np.array([-3.,1.,-7.,2.,-5.,-3.]);a,b,d0=np.exp(p[:3]);f=expit(p[4]);tau=np.exp(p[5])
        def rhs(t,y):
            P,L=y;D=P+L
            G=((a/(D+d0)+b*D*D)*.1+.01/(D+d0))*(1-D)
            return 4*f*L/tau,G-(4*f+(1-f)*(1-P)**2)*L/tau
        reference=solve_ivp(rhs,(0,10),(0,0),method='Radau',rtol=1e-10,atol=1e-12)
        result=self.solver.integrate(p,[10.],[1.],[.1],1e-10,fixation_multiplier=[4.])
        np.testing.assert_allclose([result['persistent'][-1],result['labile'][-1]],reference.y[:,-1],atol=2e-9,rtol=2e-8)
        self.assertGreaterEqual(result['available'][-1],0.)
        with self.assertRaises(ValueError):self.solver.integrate(p,[1.],[0.],[0.],fixation_multiplier=[-1.])

    def test_rest_recovery_does_not_refund_persistent_damage(self):
        p=np.array([-3.,1.,-7.,2.,-5.,-3.])
        result=self.solver.integrate(p,[1.,10.],[.1,0.],[0.,0.])
        self.assertGreater(result['persistent'][2],result['persistent'][1])
        self.assertLess(result['labile'][2],result['labile'][1])
        self.assertGreater(result['available'][2],result['available'][1])

    def test_voltage_fixation_changes_branching_not_generation_inventory(self):
        p=np.zeros(26);p[:6]=[-3.,1.,-7.,2.,-5.,-3.];p[15]=-8.;p[19]=10.;p[22]=2.;p[23]=1.;p[25]=5.
        z=.5;x=.03
        case=dict(dt=np.array([2.]),edges=np.array([0.,2.]),initial={'tau_s':20.},repeat_rows=[{'first_temperature_c':25.}],
                  initial_transport_ratio=1.,calendar_moments=np.array([[z],[x],[z*z],[x*x],[z*x]]),
                  joint=dict(row=np.array([0]),weight=np.array([.1]),mean=np.array([[0.,0.,0.]]),covariance=np.zeros((1,6))))
        expected=self.solver.integrate(p,[2.],[.1],[2*np.exp(-8)],fixation_multiplier=[np.exp(10*x+5*(z-.3))])
        actual=self.solver.history(p,case,{})
        for key in ('persistent','labile','available'):np.testing.assert_allclose(actual[key],expected[key],atol=1e-13)
        p[25]=0.;old=self.solver.history(p[:-1],case,{})
        restored=self.solver.history(p,case,{})
        np.testing.assert_array_equal(old['persistent'],restored['persistent'])

    def test_cold_and_warm_forcing_share_one_material_inventory(self):
        p=np.zeros(29);p[:6]=[-3.,1.,-7.,2.,-5.,-3.];p[15]=-8.;p[18]=20.;p[22]=2.;p[23]=1.;p[27]=np.log(.2);p[28]=40.
        for temperature in (0.,25.,45.):
            x=1-298.15/(temperature+273.15)
            case=dict(dt=np.array([2.]),edges=np.array([0.,2.]),initial={'tau_s':20.},repeat_rows=[{'first_temperature_c':25.}],
                initial_transport_ratio=1.,calendar_moments=np.zeros((5,1)),
                joint=dict(row=np.array([0]),weight=np.array([.1]),mean=np.array([[0.,0.,x]]),covariance=np.zeros((1,6))))
            charge=.1*(np.exp(20*x)+.2*np.exp(-40*x))/1.2
            expected=self.solver.integrate(p[:25],[2.],[charge],[2*np.exp(-8)])
            actual=self.solver.history(p,case,{})
            self.assertNotIn('mature',actual)
            np.testing.assert_allclose(actual['persistent'],expected['persistent'],atol=1e-13)
            np.testing.assert_allclose(actual['available']+actual['persistent']+actual['labile'],1,atol=2e-16)

    def test_current_forcing_cache_and_inventory(self):
        p=np.zeros(30);p[:6]=[-3.,1.,-7.,2.,-5.,-3.];p[15]=-8.;p[18]=20.;p[22]=2.;p[23]=1.;p[27]=np.log(.2);p[28]=40.
        x=.02;r=np.log(1.05/1.5)
        case=dict(dt=np.array([2.]),edges=np.array([0.,2.]),initial={'tau_s':20.},repeat_rows=[{'first_temperature_c':25.}],
            initial_transport_ratio=1.,calendar_moments=np.zeros((5,1)),
            joint=dict(row=np.array([0]),weight=np.array([.1]),mean=np.array([[0.,0.,x,r]]),covariance=np.zeros((1,10))))
        for power in (0.,-2.,3.,0.):
            p[29]=power
            charge=.1*(np.exp(20*x)+.2*np.exp(-40*x))/1.2*np.exp(power*r)
            expected=self.solver.integrate(p[:25],[2.],[charge],[2*np.exp(-8)])
            actual=self.solver.history(p,case,{})
            np.testing.assert_allclose(actual['persistent'],expected['persistent'],atol=1e-13)
            np.testing.assert_allclose(actual['available']+actual['persistent']+actual['labile'],1,atol=2e-16)
        case['joint']['mean']=case['joint']['mean'][:,:3]
        with self.assertRaisesRegex(ValueError,'four-dimensional'):self.solver.history(p,case,{})

    def test_calendar_exponential_preserves_voltage_mixture(self):
        p=np.zeros(25);p[:6]=[-3.,1.,-7.,2.,-5.,-3.];p[15]=-8.;p[16]=8.;p[19]=10.;p[22]=2.;p[23]=1.
        case=dict(dt=np.array([2.]),edges=np.array([0.,2.]),initial={'tau_s':20.},repeat_rows=[{'first_temperature_c':25.}],initial_transport_ratio=1.,calendar_moments=np.zeros((5,1)),
            joint=dict(row=np.array([0]),weight=np.array([0.]),mean=np.zeros((1,3)),covariance=np.zeros((1,6))),
            calendar_joint=dict(row=np.array([0,0]),weight=np.array([1.,1.]),mean=np.array([[-.5,0.],[.5,0.]]),covariance=np.zeros((2,3))))
        expected=self.solver.integrate(p,[2.],[0.],[np.exp(-8)*(np.exp(-4)+np.exp(4))])
        actual=self.solver.history(p,case,{'calendar_quadrature':True})
        np.testing.assert_allclose(actual['persistent'],expected['persistent'],atol=1e-13)
        case.pop('calendar_joint')
        with self.assertRaisesRegex(ValueError,'calendar quadrature'):self.solver.history(p,case,{'calendar_quadrature':True})

    def test_load_transients_use_existing_finite_stock_and_explicit_flag(self):
        p=np.zeros(33);p[:6]=[-3.,1.,-7.,2.,-5.,-3.]
        p[15]=-8.;p[18]=20.;p[22]=2.;p[23]=1.;p[27]=np.log(.2);p[28]=40.;p[31]=2.;p[32]=np.log(3.)
        x=.02;v=.1
        case=dict(dt=np.array([2.]),edges=np.array([0.,2.]),initial={'tau_s':20.},repeat_rows=[{'first_temperature_c':25.}],
            initial_transport_ratio=1.,calendar_moments=np.zeros((5,1)),
            joint=dict(row=np.array([0]),weight=np.array([.1]),mean=np.array([[0.,0.,x,0.]]),covariance=np.zeros((1,10))),
            pulse_joint=dict(row=np.array([0]),weight=np.array([.03]),mean=np.array([[v,x]]),covariance=np.zeros((1,3))))
        charge=(.1+3*.03*np.exp(2*v))*(np.exp(20*x)+.2*np.exp(-40*x))/1.2
        expected=self.solver.integrate(p[:32],[2.],[charge],[2*np.exp(-8)])
        actual=self.solver.history(p,case,{'pulse_exposure':True})
        for key in expected:np.testing.assert_allclose(actual[key],expected[key],atol=1e-13)
        np.testing.assert_allclose(actual['available']+actual['persistent']+actual['labile'],1.,atol=2e-16)
        with self.assertRaisesRegex(ValueError,'pulse forcing'):self.solver.history(p,case,{})
        with self.assertRaisesRegex(ValueError,'pulse forcing'):self.solver.history(p[:32],case,{'pulse_exposure':True})
        p[20]=.7
        case['pulse_joint']['mean']=np.array([[v,x,np.log(.5)]])
        case['pulse_joint']['covariance']=np.zeros((1,6))
        weighted=(.1+3*.03*np.exp(2*v)*.5**.7)*(np.exp(20*x)+.2*np.exp(-40*x))/1.2
        expected=self.solver.integrate(p[:32],[2.],[weighted],[2*np.exp(-8)])
        actual=self.solver.history(p,case,{'pulse_exposure':True,'pulse_charge_depth':True})
        for key in expected:np.testing.assert_allclose(actual[key],expected[key],atol=1e-13)
        with self.assertRaisesRegex(ValueError,'charge-depth'):self.solver.history(p,case,{'pulse_exposure':True})
        p[29]=-1.5;rate=np.log(2.)
        case['pulse_joint']['mean']=np.array([[v,x,np.log(.5),rate]])
        case['pulse_joint']['covariance']=np.zeros((1,10))
        weighted=(.1+3*.03*np.exp(2*v)*.5**.7*2**-1.5)*(np.exp(20*x)+.2*np.exp(-40*x))/1.2
        expected=self.solver.integrate(p[:32],[2.],[weighted],[2*np.exp(-8)])
        actual=self.solver.history(p,case,{'pulse_exposure':True,'pulse_charge_depth':True,'pulse_discharge_loaded':True})
        for key in expected:np.testing.assert_allclose(actual[key],expected[key],atol=1e-13)
        with self.assertRaisesRegex(ValueError,'loaded-current'):self.solver.history(p,case,{'pulse_exposure':True,'pulse_charge_depth':True})
        warm_profile=dict(pulse_exposure=True,pulse_charge_depth=True,pulse_discharge_loaded=True,warm_pulse=True,pulse_clock='fast-polarization',pulse_threshold_a=3.25)
        with self.assertRaisesRegex(ValueError,'clock/threshold'):self.solver.history(p,case,warm_profile)
        case['pulse_metadata']=dict(clock='fast-polarization',threshold_a=3.25)
        charge=.1*(np.exp(20*x)+.2*np.exp(-40*x))/1.2+3*.03*np.exp(2*v)*.5**.7*2**-1.5*np.exp(20*x)
        expected=self.solver.integrate(p[:32],[2.],[charge],[2*np.exp(-8)])
        actual=self.solver.history(p,case,warm_profile)
        for key in expected:np.testing.assert_allclose(actual[key],expected[key],atol=1e-13)
        case.pop('pulse_joint')
        with self.assertRaisesRegex(ValueError,'pulse forcing'):self.solver.history(p,case,{'pulse_exposure':True})

    def test_cold_current_preserves_legacy_and_separates_charge_response(self):
        p=np.zeros(34);p[:6]=[-3.,1.,-7.,2.,-5.,-3.]
        p[15]=-8.;p[18]=20.;p[22]=2.;p[23]=1.;p[27]=np.log(.2)
        p[28]=40.;p[29]=-1.5;p[31]=2.;p[33]=p[29]
        x=-.02;rate=np.log(.7)
        case=dict(dt=np.array([2.]),edges=np.array([0.,2.]),initial={'tau_s':20.},repeat_rows=[{'first_temperature_c':25.}],
            initial_transport_ratio=1.,calendar_moments=np.zeros((5,1)),
            joint=dict(row=np.array([0]),weight=np.array([.1]),mean=np.array([[0.,0.,x,rate]]),covariance=np.zeros((1,10))))
        legacy=self.solver.history(p[:32],case,{})
        actual=self.solver.history(p,case,{'separate_cold_current':True})
        for key in legacy:np.testing.assert_array_equal(actual[key],legacy[key])
        p[33]=3.
        charge=.1*(np.exp(20*x-1.5*rate)+.2*np.exp(-40*x+3*rate))/1.2
        expected=self.solver.integrate(p[:32],[2.],[charge],[2*np.exp(-8)])
        actual=self.solver.history(p,case,{'separate_cold_current':True})
        for key in expected:np.testing.assert_allclose(actual[key],expected[key],atol=1e-13)
        self.assertLess(actual['persistent'][-1],legacy['persistent'][-1])
        np.testing.assert_allclose(actual['available']+actual['persistent']+actual['labile'],1.,atol=2e-16)
        with self.assertRaisesRegex(ValueError,'extended coefficients'):self.solver.history(p,case,{})
        p[32]=1.
        with self.assertRaisesRegex(ValueError,'extended coefficients'):self.solver.history(p,case,{'separate_cold_current':True})

    def test_independent_activation_joint_forcing_and_legacy_limit(self):
        p=np.zeros(35);p[:6]=[-3.,1.,-7.,2.,-5.,-3.]
        p[15]=-8.;p[18]=20.;p[19]=10.;p[22]=2.;p[23]=1.;p[27]=np.log(.2);p[28]=40.;p[31]=2.;p[34]=p[19]
        x=.05
        case=dict(dt=np.array([2.]),edges=np.array([0.,2.]),initial={'tau_s':20.},repeat_rows=[{'first_temperature_c':25.}],initial_transport_ratio=1.,
            joint=dict(row=np.array([0]),weight=np.array([.1]),mean=np.array([[0.,0.,x,0.]]),covariance=np.zeros((1,10))),
            calendar_joint=dict(row=np.array([0]),weight=np.array([2.]),mean=np.array([[0.,x]]),covariance=np.zeros((1,3))))
        base=dict(thermal_recovery=True,calendar_quadrature=True)
        old=self.common_clock.history(p[:32],case,base)
        profile=dict(base,independent_recovery_activation=True)
        new=self.common_clock.history(p,case,profile)
        for key in old:np.testing.assert_array_equal(old[key],new[key])
        p[34]=50.
        q=.1*(np.exp(p[18]*x)+.2*np.exp(-p[28]*x))/1.2
        expected=self.common_clock.integrate(p,[2.],[q],[2*np.exp(-8)],fixation_multiplier=[np.exp(10*x)],recovery_multiplier=[np.exp(50*x)])
        actual=self.common_clock.history(p,case,profile)
        for key in expected:np.testing.assert_allclose(actual[key],expected[key],atol=1e-13)
        self.assertLess(actual['persistent'][-1],old['persistent'][-1])
        with self.assertRaisesRegex(ValueError,'extended coefficients'):self.common_clock.history(p,case,base)

    def test_common_thermal_clock_matches_independent_recombination_ode(self):
        p=np.zeros(23);p[:6]=[-3.,1.,-7.,2.,-3.,-2.];p[22]=2.
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);rate=np.exp(-p[5]);thermal=3.
        def rhs(t,y):
            P,L=y;D=P+L
            generation=((a/(D+d0)+b*D*D)*.1+.01/(D+d0))*(1-D)
            fix=f*rate*thermal*L;recover=(1-f)*rate*thermal*(1-P)**2*L
            return fix,generation-fix-recover
        reference=solve_ivp(rhs,(0,10),(0,0),method='Radau',rtol=1e-10,atol=1e-12)
        result=self.common_clock.integrate(p,[10.],[1.],[.1],1e-10,fixation_multiplier=[thermal])
        np.testing.assert_allclose([result['persistent'][-1],result['labile'][-1]],reference.y[:,-1],atol=2e-9,rtol=2e-8)
        legacy=self.solver.integrate(p,[10.],[1.],[.1],1e-10)
        same=self.common_clock.integrate(p,[10.],[1.],[.1],1e-10)
        np.testing.assert_array_equal(legacy['persistent'],same['persistent'])
        np.testing.assert_allclose(result['available']+result['persistent']+result['labile'],1,atol=2e-16)

    def test_fitted_recovery_power_matches_independent_ode(self):
        p=np.zeros(23);p[:6]=[-3.,1.,-7.,2.,-3.,-2.];p[22]=7.5
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);tau=np.exp(p[5])
        def rhs(t,y):
            P,L=y;D=P+L
            generation=((a/(D+d0)+b*D*D)*.1+.01/(D+d0))*(1-D)
            return f*L/tau,generation-(f+(1-f)*(1-P)**p[22])*L/tau
        reference=solve_ivp(rhs,(0,10),(0,0),method='Radau',rtol=1e-10,atol=1e-12)
        result=self.solver.integrate(p,[10.],[1.],[.1],1e-10)
        np.testing.assert_allclose([result['persistent'][-1],result['labile'][-1]],reference.y[:,-1],atol=2e-9,rtol=2e-8)

    def test_separate_structural_feedback_and_legacy_limit(self):
        p=np.zeros(24);p[:6]=[-3.,2.,-7.,2.,-3.,-2.];p[22]=2.;p[23]=.15
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);tau=np.exp(p[5])
        def rhs(t,y):
            P,L=y;D=P+L
            generation=(a/(D+d0)+b*(P+p[23]*L)**2)*(.1+.01/a)*(1-D)
            return f*L/tau,generation-(f+(1-f)*(1-P)**2)*L/tau
        for weight in (0., .15):
            # Include the persistent-only endpoint used by the stable-law
            # candidate, against an independent implicit ODE integrator.
            p[23]=weight
            reference=solve_ivp(rhs,(0,10),(0,0),method='Radau',rtol=1e-10,atol=1e-12)
            result=self.shared.integrate(p,[10.],[1.],[.1],1e-10)
            np.testing.assert_allclose([result['persistent'][-1],result['labile'][-1]],reference.y[:,-1],atol=2e-9,rtol=2e-8)
            self.assertGreaterEqual(result['available'].min(),0.)
            np.testing.assert_allclose(result['persistent']+result['labile']+result['available'],1.,atol=2e-16)
        p[23]=1.
        legacy=self.shared.integrate(p[:23],[10.],[1.],[.1],1e-10)
        explicit=self.shared.integrate(p,[10.],[1.],[.1],1e-10)
        for key in legacy:np.testing.assert_array_equal(legacy[key],explicit[key])

    def test_calendar_feedback_does_not_change_cycle_or_stock_ledgers(self):
        p=np.zeros(25);p[:6]=[-3.,2.,-7.,2.,-3.,-2.];p[22]=2.;p[23]=1.;p[24]=np.log(4.)
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);tau=np.exp(p[5])
        def rhs(t,y):
            P,L=y;D=P+L
            generation=((a/(D+d0)+b*D*D)*.1+.01*(1/(D+d0)+4*b/a*D*D))*(1-D)
            return f*L/tau,generation-(f+(1-f)*(1-P)**2)*L/tau
        reference=solve_ivp(rhs,(0,10),(0,0),method='Radau',rtol=1e-10,atol=1e-12)
        result=self.shared.integrate(p,[10.],[1.],[.1],1e-10)
        np.testing.assert_allclose([result['persistent'][-1],result['labile'][-1]],reference.y[:,-1],atol=2e-9,rtol=2e-8)
        cycle=self.shared.integrate(p,[10.],[1.],[0.],1e-10)
        old=self.shared.integrate(p[:24],[10.],[1.],[0.],1e-10)
        for key in old:np.testing.assert_array_equal(cycle[key],old[key])

    def test_zero_and_storage_generation(self):
        p=np.array([-3.,1.,-7.,2.,-5.,-3.])
        zero=self.solver.integrate(p,[1.,10.],[0.,0.],[0.,0.])
        np.testing.assert_array_equal(zero['available'],1.)
        calendar=self.solver.integrate(p,[1.,10.],[0.,0.],[.01,.1])
        self.assertGreater(calendar['persistent'][-1],0.)

    def test_duration_integral_and_domain(self):
        t=np.array([1.,2.,4.]);y=np.array([9.,3.,5.]);edges=np.array([0.,1.,1.5,3.,5.])
        np.testing.assert_allclose(integral_at(t,y,edges),[0.,0.,1.5,8.,13.])
        with self.assertRaises(ValueError):integral_at([2.,1.],np.ones(2),edges)
        with self.assertRaises(ValueError):self.solver.integrate(np.zeros(6),[1.],[-1.],[0.])
        for tolerance in (0.,-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):self.solver.integrate(np.zeros(6),[1.],[0.],[0.],tolerance)
        p=np.zeros(21);p[20]=.5
        with self.assertRaisesRegex(ValueError,'joint measured forcing'):self.solver.history(p,{}, {})

    def test_counter_bin_ownership_preserves_original_clock_order(self):
        seconds=np.array([.1,300.,600.,12345.6789])
        expected=42702.67+seconds/86400-42703.87894435593
        actual=counter_times(42702.67,seconds,42703.87894435593)
        np.testing.assert_array_equal(actual,expected)
        edges=np.r_[expected[0]-1.,expected,expected[-1]+1.]
        np.testing.assert_array_equal(np.searchsorted(edges,actual,side='left')-1,[0,1,2,3])
