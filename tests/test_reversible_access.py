import math
import unittest

import numpy as np
from scipy.optimize import brentq

from scripts.battery_models.reversible_access import advance,partition,history
from scripts.battery_models.reversible_aging_pair import simulate,recovery_intervals,weighted_exposure


class ReversibleAccess(unittest.TestCase):
    def test_rest_recovers_accessibility_without_changing_destroyed_stock(self):
        x=advance(.3,0.,1/10.,20.)
        self.assertAlmostEqual(x,.3*math.exp(-2),places=15)
        before=partition(42.,.25,.3);after=partition(42.,.25,x)
        self.assertEqual(before[0],after[0])
        self.assertAlmostEqual(sum(before),42.)
        self.assertAlmostEqual(sum(after),42.)
        self.assertAlmostEqual(after[2]-before[2],before[1]-after[1])

    def test_exact_semigroup_and_loading_equilibrium(self):
        for loading,recovery in [(0.,0.),(0.,.1),(.2,0.),(.2,.1)]:
            full=advance(.13,loading,recovery,17.)
            split=advance(advance(.13,loading,recovery,3.),loading,recovery,14.)
            self.assertAlmostEqual(full,split,places=14)
            self.assertGreaterEqual(full,0.);self.assertLessEqual(full,1.)
        self.assertAlmostEqual(advance(0.,.2,.1,1000.),2/3,places=14)

    def test_invalid_states_and_rates_rejected_not_clipped(self):
        for args in [(-.01,.1,.1,1.),(1.01,.1,.1,1.),(.2,-1.,1.,1.),(.2,1.,1.,-1.),(.2,float('nan'),1.,1.)]:
            with self.assertRaises(ValueError):advance(*args)

    def test_bidiagonal_history_matches_exact_scalar_recurrence(self):
        rng=np.random.default_rng(41)
        load=10**rng.uniform(-8,2,300);recovery=10**rng.uniform(-8,2,300);dt=10**rng.uniform(-8,2,300)
        x=.4;expected=[x]
        for a,b,t in zip(load,recovery,dt):x=advance(x,a,b,t);expected.append(x)
        np.testing.assert_allclose(history(.4,load,recovery,dt),expected,rtol=3e-14,atol=3e-15)

    def test_replay_rest_leaves_irreversible_damage_fixed(self):
        # Actual load ends at day10; no capacity measurement is fed to states.
        q=np.r_[np.full(20,.01),np.zeros(40)][:,None]
        c=dict(edges=np.arange(61)*.5,dose=q,absolute_dose=2*q,
               voltage=np.array([3.7]),positions=np.array([0,20,60]))
        p=[*np.log([.001,.2,.01]),0.,math.log(.5),math.log(5.)]
        o=simulate(p,c,True)
        np.testing.assert_array_equal(o['damage'][20:],np.full(41,o['damage'][20]))
        self.assertGreater(o['prediction'][2],o['prediction'][1])
        self.assertLessEqual(o['prediction'][2],o['healthy'][-1])
        np.testing.assert_allclose(o['damage']+o['healthy']*o['blocked']+o['available'],1.,atol=2e-16)

    def test_zero_accessibility_coupling_reproduces_irreversible_model(self):
        c=dict(edges=np.arange(101)*.1,dose=np.full((100,1),.001),absolute_dose=np.full((100,1),.002),
               voltage=np.array([3.9]),positions=np.array([10,40,100]))
        p=[*np.log([.001,.2,.01]),5.]
        a=simulate(p,c,False)['prediction'];b=simulate([*p,-100.,math.log(10.)],c,True)['prediction']
        np.testing.assert_allclose(a,b,atol=1e-14)

    def test_stiff_initial_damage_matches_analytical_passivation_integral(self):
        a,d0=.001,.0001
        c=dict(edges=np.arange(101)*.1,dose=np.full((100,1),.02),absolute_dose=np.full((100,1),.04),
               voltage=np.array([3.7]),positions=np.array([0,100]))
        p=[math.log(a),-100.,math.log(d0),0.]
        result=simulate(p,c,False)['prediction'][-1]
        expected=1-brentq(lambda d:-(1+d0)*np.log1p(-d)-d-a*2,0.,.999)
        self.assertAlmostEqual(result,expected,delta=2e-10)

    def test_recovery_interval_selection_does_not_read_capacity(self):
        c=dict(days=np.array([0.,20.,40.]),positions=np.array([0,1,2]),dose=np.array([[.005],[.1]]))
        np.testing.assert_array_equal(recovery_intervals(c),[0])

    def test_voltage_quadrature_agrees_with_unbinned_exponential_bound(self):
        center,beta=3.9,15.
        delta=np.array([-.0062,-.003,.001,.004,.0062]);q=np.array([1.,3.,5.,2.,1.])
        case=dict(voltage=np.array([center]),dose=np.array([[sum(q)]]),
                  positive_m1=np.array([[q@delta]]),positive_m2=np.array([[q@(delta*delta)]]))
        actual=weighted_exposure(case,beta)[0]
        exact=q@np.exp(beta*(center+delta-3.7))
        bound=sum(q)*math.exp(beta*(center-3.7)+max(abs(beta*delta)))*max(abs(beta*delta))**3/6
        self.assertLess(abs(actual-exact),bound)
        midpoint=sum(q)*math.exp(beta*(center-3.7))
        self.assertLess(abs(actual-exact),abs(midpoint-exact))


if __name__=='__main__':unittest.main()
