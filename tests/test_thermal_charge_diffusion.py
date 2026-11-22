import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from scripts.battery_models.charge_diffusion import driven_trajectory, cutoff
from scripts.battery_models.thermal_charge_diffusion import Circuit, conditional_cutoff, voltage, fresh_component


class ThermalChargeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory()
        cls.circuit=Circuit(Path(cls.folder.name)/'kernel')

    @classmethod
    def tearDownClass(cls):cls.folder.cleanup()

    def test_constant_temperature_retains_exact_linear_current_circuit(self):
        t=np.array([0,1e-5,.1,1,10,100,1000,2000.])
        current=np.array([-3,-3,-3,-1,0,-2,0,0.])
        actual=self.circuit.trajectory(t,current,np.full(t.shape,25.),capacity=3.3,
            fraction=.3,tau_25=40.,theta_tau=30.,fast_r=.05,initial_soc=.9)
        exact=driven_trajectory(t,current,.9,3.3,.3,40.,.04,.05)
        for key in ('mean','surface','bulk'):
            np.testing.assert_allclose(actual[key],exact[key],atol=1e-12)
        np.testing.assert_allclose(actual['fast'],exact['fast_voltage'],atol=1e-12)

    def test_variable_temperature_matches_independent_ode_and_charge_balance(self):
        q=3.3;fraction=.3
        def rhs(t,y):
            current=-2+t/100;temperature=10+t/5
            tau=40*np.exp(30*(298.15/(temperature+273.15)-1))
            return [current/(3600*q),current/(3600*q*fraction)-y[1]/tau,(.05*current-y[2])/3]
        exact=solve_ivp(rhs,(0,100),[.9,0,0],rtol=1e-11,atol=1e-13,dense_output=True)
        errors=[]
        for step in (.2,.1):
            t=np.arange(0,100+step/2,step);current=-2+t/100
            actual=self.circuit.trajectory(t,current,10+t/5,capacity=q,fraction=fraction,
                tau_25=40.,theta_tau=30.,fast_r=.05,initial_soc=.9)
            reference=exact.sol(t)
            errors.append(float(max(abs(actual['surface']-(reference[0]+(1-fraction)*reference[1])))))
            np.testing.assert_allclose(fraction*actual['surface']+(1-fraction)*actual['bulk'],actual['mean'],atol=2e-16)
            np.testing.assert_allclose(actual['mean'],.9+(-2*t+t*t/200)/(3600*q),atol=2e-14)
        self.assertLess(errors[1],1e-7)
        self.assertLess(errors[1],errors[0]/3.9)

    def test_three_volumes_match_conservative_ode(self):
        fractions=np.array([.3,.49,.21]);q=3.3
        g1=fractions[0]*fractions[1]/(fractions[0]+fractions[1])/40
        g2=fractions[0]*fractions[2]/(fractions[0]+fractions[2])/400
        def rhs(t,z):
            mobility=np.exp(-20*(298.15/(283.15+t/5)-1))
            one=g1*(z[1]-z[0])*mobility;two=g2*(z[2]-z[0])*mobility
            return [((-2+t/100)/(3600*q)+one+two)/fractions[0],-one/fractions[1],-two/fractions[2]]
        t=np.linspace(0,100,2001)
        reference=solve_ivp(rhs,(0,100),[.9]*3,rtol=1e-11,atol=1e-13,t_eval=t)
        actual=self.circuit.three_volume(t,-2+t/100,10+t/5,capacity=q,fraction=.3,
            tau_25=40.,theta_tau=20.,fast_r=.05,initial_soc=.9,slow_ratio=10.,deep_fraction=.3)
        np.testing.assert_allclose(np.vstack([actual[k] for k in ('surface','bulk','deep')]),reference.y,atol=1e-8)
        np.testing.assert_allclose(sum(fractions[i]*actual[k] for i,k in enumerate(('surface','bulk','deep'))),actual['mean'],atol=3e-16)

    def test_own_cutoff_matches_analytic_circuit_without_source_rest_leak(self):
        t=np.r_[np.linspace(0,3000,101),np.linspace(3001,5000,100)]
        i=np.where(t<=3000,-3.,0.)
        temp=np.where(t<=3000,25.,5.)
        ocv=[3.5,.7,.08,.005]
        parameters=dict(capacity=3.3,fraction=.3,tau_25=40.,theta_tau=30.,fast_r=.05,initial_soc=.99)
        actual=conditional_cutoff(self.circuit,t,i,temp,3000,parameters,ocv,.04,4.)
        expected=cutoff(-3.,.99,3.3,.3,40.,.04,.05,ocv)
        self.assertTrue(actual['valid_domain'])
        self.assertGreater(actual['extrapolated_cc_seconds'],0)
        self.assertAlmostEqual(actual['capacity_ah'],expected['capacity_ah'],places=6)

    def test_age_excess_does_not_inherit_fresh_temperature_activation(self):
        t=np.linspace(0,100,2001); fractions=np.array([.3,.49,.21]);q=3.3
        g1=fractions[0]*fractions[1]/(fractions[0]+fractions[1])/100
        g2=fractions[0]*fractions[2]/(fractions[0]+fractions[2])/1000
        def rhs(time,z):
            scale=.4*np.exp(20*(298.15/(283.15+time/5)-1))+.6
            one=g1*(z[1]-z[0])/scale;two=g2*(z[2]-z[0])/scale
            return [((-2+time/100)/(3600*q)+one+two)/fractions[0],-one/fractions[1],-two/fractions[2]]
        reference=solve_ivp(rhs,(0,100),[.9]*3,rtol=1e-11,atol=1e-13,t_eval=t)
        actual=self.circuit.three_volume(t,-2+t/100,10+t/5,capacity=q,fraction=.3,
            tau_25=100.,fresh_tau_25=40.,theta_tau=20.,fast_r=.05,initial_soc=.9,slow_ratio=10.,deep_fraction=.3)
        np.testing.assert_allclose(np.vstack([actual[k] for k in ('surface','bulk','deep')]),reference.y,atol=1e-8)
        temperatures=np.array([5.,25.,45.]);state={'surface':np.full(3,.5),'fast':np.zeros(3)}
        ocv=[3.5,.7,.08,.005]
        actual_v=voltage(state,np.full(3,-3.),temperatures,ocv,.2,4.,fresh_r_25=.05)
        from scripts.battery_models.charge_diffusion import potential
        expected_v=potential(.5,ocv)-3*(.05*np.exp(4*(298.15/(temperatures+273.15)-1))+.15)
        np.testing.assert_allclose(actual_v,expected_v,atol=1e-14)
        self.assertEqual(fresh_component(np.nextafter(.05,0),.05),np.nextafter(.05,0))
        with self.assertRaises(ValueError):fresh_component(.049,.05)

    def test_nonuniform_initial_charge_relaxes_without_creating_charge(self):
        fractions=np.array([.3,.49,.21]);initial=np.array([.9,.5,.2])
        t=np.linspace(0,1000,501)
        state=self.circuit.three_volume(t,np.zeros_like(t),np.full_like(t,25.),
            capacity=3.3,fraction=.3,tau_25=40.,theta_tau=20.,fast_r=.05,
            initial_soc=.99,slow_ratio=10.,deep_fraction=.3,initial_nodes=initial)
        np.testing.assert_allclose([state[k][0] for k in ('surface','bulk','deep')],initial,atol=1e-15)
        total=sum(fractions[i]*state[k] for i,k in enumerate(('surface','bulk','deep')))
        np.testing.assert_allclose(total,fractions@initial,atol=4e-16)
        self.assertLess(state['surface'][-1],initial[0])
        self.assertGreater(state['deep'][-1],initial[2])

    def test_temperature_refinement_can_move_cutoff_past_old_bracket(self):
        t=np.array([0.,1000.,2000.,3000.]);i=np.full(4,-3.);temp=np.array([25.,25.,25.,40.])
        parameters=dict(capacity=3.3,fraction=.3,tau_25=100.,theta_tau=30.,fast_r=.05,initial_soc=.99)
        ocv=[3.5,.7,.08,.005]
        coarse=self.circuit.trajectory(t,i,temp,**parameters)
        threshold=float(voltage(coarse,i,temp,ocv,.04,4.)[-1]+1e-9)
        event=conditional_cutoff(self.circuit,t,i,temp,3000.,parameters,ocv,.04,4.,threshold=threshold)
        self.assertGreater(event['seconds'],3000.)
        self.assertTrue(event['valid_domain'])
        self.assertAlmostEqual(event['capacity_ah'],3*event['seconds']/3600,places=10)
