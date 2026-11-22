import tempfile
from pathlib import Path
import unittest
import numpy as np
from scripts.battery_models.maturation import Simulator,interval,reference
from scripts.battery_models.reversible_aging_pair import weighted_exposure


class MaturationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.sim=Simulator(Path(cls.temp.name)/'kernel')
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_rest_only_partly_recovers(self):
        p,l=interval(.1,.3,100.,0.,.001,.5,.01,.4,2.)
        self.assertAlmostEqual(p,.22);self.assertLess(l,1e-20)

    def test_subnormal_error_norm_does_not_delete_residual_stock(self):
        import warnings
        for exponent in (160,170,180,300):
            initial=10.**-exponent
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                p,l=interval(.05,initial,.03125,0.,.08,7.,.0001,.0019,.02,recovery_power=2.)
            # Persistent change is below double precision; labile remains
            # positive and follows the analytically constant-P limit.
            expected=np.exp(-(.0019+(1-.0019)*.95**2)*.03125/.02)
            self.assertEqual(p,.05)
            self.assertAlmostEqual(l/initial,expected,places=10)

    def test_equal_total_damage_remembers_history(self):
        young=sum(interval(0.,.3,2.,0.,.001,.5,.01,.4,2.))
        old=sum(interval(.3,0.,2.,0.,.001,.5,.01,.4,2.))
        self.assertLess(young,old);self.assertAlmostEqual(old,.3)

    def test_new_damage_is_initially_labile(self):
        p,l=interval(0.,0.,1e-6,.1,.001,.5,.01,.4,2.)
        self.assertGreater(l,0);self.assertLess(p/l,1e-6)

    def test_zero_recovery_and_zero_fixation_limits(self):
        p,l=interval(.1,.3,2.,0.,.001,.5,.01,1.,2.)
        self.assertAlmostEqual(p+l,.4)
        p,l=interval(.1,.3,100.,0.,.001,.5,.01,0.,2.)
        self.assertAlmostEqual(p,.1);self.assertLess(l,1e-20)

    def test_compiled_independent_solver_and_ledger(self):
        rng=np.random.default_rng(7);dt=10**rng.uniform(-3,1,60)
        q=10**rng.uniform(-6,-1,(60,1));q[20:40]=0
        case=dict(edges=np.r_[0.,np.cumsum(dt)],dose=q,absolute_dose=2*q,
                  voltage=np.array([3.7]),positions=np.arange(61))
        for fraction_logit in (-5.,0.,5.):
            p=[*np.log([.001,.5,.001]),0.,fraction_logit,np.log(.5)]
            a=self.sim(p,case);b=reference(p,case)
            for field in ('persistent','labile','available'):
                np.testing.assert_allclose(a[field],b[field],atol=3e-9,rtol=3e-7)
            self.assertTrue(np.all(np.diff(a['persistent'])>=0))
            self.assertTrue(np.all(np.diff(a['damage'][20:41])<=1e-14))
            self.assertTrue(np.all(a['labile']>=0));self.assertTrue(np.all(a['available']>=0))
            np.testing.assert_allclose(a['persistent']+a['labile']+a['available'],1.,atol=2e-16)

    def test_invalid_state_rejected(self):
        with self.assertRaises(ValueError):interval(.9,.2,1.,0.,.1,1.,.01,.5,1.)
        with self.assertRaises(ValueError):interval(.1,.2,1.,0.,.1,1.,.01,1.1,1.)

    def test_mismatched_history_rejected_before_native_pointer_call(self):
        case=dict(edges=np.arange(10.),dose=np.ones((3,1)),
                  voltage=np.array([3.7]),positions=np.array([0,9]))
        p=[*np.log([.01,1.,.01]),0.,0.,np.log(2.)]
        with self.assertRaisesRegex(ValueError,'one exposure value'):
            self.sim(p,case)

    def test_sparse_voltage_quadrature_matches_dense(self):
        rng=np.random.default_rng(3);q=rng.random((40,50));q[q<.9]=0
        c=dict(dose=q,voltage=np.linspace(2.5,4.3,50),
               positive_m1=q*.001,positive_m2=q*.000002)
        for beta in (0.,5.,15.):
            np.testing.assert_allclose(self.sim.exposure(c,beta),weighted_exposure(c,beta),rtol=5e-15,atol=1e-13)

    def test_exposure_cache_releases_dead_histories(self):
        import gc
        import weakref
        self.sim._forcing=[]
        c=dict(dose=np.ones((10,1)),voltage=np.array([3.7]))
        original=weakref.ref(c['dose']);self.sim.exposure(c,2.)
        del c;gc.collect();self.assertIsNone(original())
        c=dict(dose=np.full((10,1),2.),voltage=np.array([3.7]))
        np.testing.assert_allclose(self.sim.exposure(c,2.),2.)
        self.assertEqual(len(self.sim._forcing),1)

    def test_accumulated_damage_slows_recombination(self):
        common=dict(dt=.001,positive_rate=0.,a=.001,b=.5,d0=.01,fraction=.4,tau=2.,recovery_power=1.)
        fresh=sum(interval(0.,.1,**common))
        aged=sum(interval(.5,.1,**common))
        self.assertLess(.6-aged,.1-fresh)

    def test_state_dependent_recovery_independent_solver(self):
        q=np.array([[.01],[.03],[0.],[0.],[.2],[0.]])
        c=dict(edges=np.array([0.,.1,1.,2.,20.,21.,200.]),dose=q,
               voltage=np.array([3.7]),positions=np.arange(7))
        p=[*np.log([.01,1.,.01]),0.,0.,np.log(2.)]
        for relative in (False,True):
            sim=Simulator(Path(self.temp.name)/f'state-dependent-{relative}',recovery_power=1.,load_per_surviving=relative)
            a=sim(p,c);b=reference(p,c,recovery_power=1.,load_per_surviving=relative)
            for field in ('persistent','labile','available'):
                np.testing.assert_allclose(a[field],b[field],atol=3e-9,rtol=3e-7)

    def test_noninteger_feedback_preserves_ledger_and_matches_ode(self):
        q=np.array([[.01],[.2],[.3],[0.],[.8],[0.]])
        c=dict(edges=np.array([0.,.1,1.,2.,20.,21.,200.]),dose=q,
               voltage=np.array([3.7]),positions=np.arange(7))
        p=[*np.log([.01,5.,.01]),0.,0.,np.log(2.)]
        for power in (1.,2.7,7.):
            sim=Simulator(Path(self.temp.name)/f'feedback-{power}',recovery_power=2.,load_per_surviving=True,generation_power=power)
            actual=sim(p,c);expected=reference(p,c,recovery_power=2.,load_per_surviving=True,generation_power=power)
            for field in ('persistent','labile','available'):
                np.testing.assert_allclose(actual[field],expected[field],atol=3e-9,rtol=3e-7)
            self.assertTrue(np.all(np.diff(actual['persistent'])>=0))
            self.assertTrue(np.all(actual['available']>=0))
            np.testing.assert_allclose(actual['persistent']+actual['labile']+actual['available'],1.,atol=2e-16)

    def test_training_prefix_preserves_exact_past_states(self):
        from scripts.battery_models.ncr_diffusion_aging import training_prefix
        case=dict(edges=np.arange(8,dtype=float),dose=np.full((7,1),.02),
            voltage=np.array([3.7]),positions=np.array([3,5,7]),first_positions=np.array([2,4,6]),
            days=np.array([3.,5.,7.]),capacity=np.ones(3),first_capacity=np.ones(3),
            repeat_rows=[dict(first_temperature_c=25.,second_temperature_c=25.) for _ in range(3)])
        prefix=training_prefix(case,2)
        p=[*np.log([.01,.5,.001]),0.,0.,np.log(.5)]
        a=self.sim(p,case);b=self.sim(p,prefix)
        for field in ('persistent','labile','available'):
            np.testing.assert_array_equal(a[field][:5],b[field])
        self.assertEqual(len(case['dose']),7)
        self.assertEqual(len(prefix['dose']),4)

if __name__=='__main__':unittest.main()
