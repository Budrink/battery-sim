import unittest
import numpy as np
from scipy.integrate import solve_ivp
from battery_models.charge_diffusion import potential,trajectory,driven_trajectory,cutoff,energy_account,initial_occupancy


class ChargeDiffusionTests(unittest.TestCase):
    def test_charge_conservation_and_rest(self):
        t=np.array([0.,50.,100.,200.,1000.])
        s=trajectory(t,-2.,100.,.8,3.,.3,150.,.05,.01)
        np.testing.assert_allclose(.3*s['surface']+.7*s['bulk'],.8+s['charge_ah']/3,atol=1e-15)
        self.assertEqual(s['mean'][2],s['mean'][-1])
        self.assertGreater(s['surface'][-1],s['surface'][2])
        self.assertLess(s['bulk'][-1],s['bulk'][2])

    def test_independent_diffusion_ode(self):
        f=.3;q=3.;tau=150.;current=-2.
        def rhs(t,y):
            d=y[0]-y[1]
            return [current/(3600*q*f)-(1-f)*d/tau,f*d/tau]
        ode=solve_ivp(rhs,(0,500),[.8,.8],rtol=1e-11,atol=1e-12,dense_output=True)
        t=np.linspace(0,500,201);s=trajectory(t,current,500,.8,q,f,tau,.05,.01)
        np.testing.assert_allclose([s['surface'],s['bulk']],ode.sol(t),atol=1e-10)

    def test_actual_ramped_current_and_zero_duration_switch(self):
        t=np.array([0.,1.,5.,10.,10.,20.,50.]);i=np.array([0.,-1.,-2.,-2.,0.,0.,0.])
        f=.3;q=3.;tau=150.
        s=driven_trajectory(t,i,.8,q,f,tau,.05,.01)
        np.testing.assert_allclose(f*s['surface']+(1-f)*s['bulk'],.8+s['charge_ah']/q,atol=1e-15)
        self.assertEqual(s['surface'][3],s['surface'][4])
        self.assertEqual(s['mean'][4],s['mean'][-1])
        state=np.array([.8,.8,0.])
        for k,dt in enumerate(np.diff(t)):
            if dt==0:continue
            def rhs(x,y):
                current=i[k]+(i[k+1]-i[k])*x/dt;d=y[0]-y[1]
                return [current/(3600*q*f)-(1-f)*d/tau,f*d/tau,(current*.01-y[2])/3]
            state=solve_ivp(rhs,(0,dt),state,rtol=1e-11,atol=1e-13).y[:,-1]
        np.testing.assert_allclose(state,[s['surface'][-1],s['bulk'][-1],s['fast_voltage'][-1]],atol=1e-10)

    def test_monotone_potential_and_inverse(self):
        p=[3.3,.7,.07,.01];z=np.linspace(0,1,1000)
        self.assertTrue(np.all(np.diff(potential(z,p))>0))
        self.assertAlmostEqual(initial_occupancy(potential(.37,p),p),.37)
        with self.assertRaises(ValueError):potential(-.1,p)

    def test_batch_cutoff_matches_independent_scalar_roots(self):
        from battery_models.charge_diffusion import cutoff_batch
        rng=np.random.default_rng(913)
        i=-rng.uniform(.1,5,48);z=rng.uniform(.1,.999,48)
        q=rng.uniform(.3,3.25,48);tau=rng.uniform(2,700,48)
        r0=rng.uniform(.01,.8,48);rf=.059
        for ocv in ([3.58,.61,.108,.001],[3.58,.61,.001,.001]):
            actual=cutoff_batch(i,z,q,.3,tau,r0,rf,ocv)
            expected=[cutoff(ii,zz,qq,.3,tt,rr,rf,ocv) for ii,zz,qq,tt,rr in zip(i,z,q,tau,r0)]
            np.testing.assert_allclose(actual['seconds'],[r['seconds'] for r in expected],atol=2e-8,rtol=1e-10)
            np.testing.assert_array_equal(actual['event'],[r['event'] for r in expected])

    def test_energy_and_cutoff(self):
        p=[3.3,.7,.07,.01]
        event=cutoff(-3.,.9,3.,.3,120.,.05,.01,p)
        self.assertEqual(event['event'],'voltage_cutoff')
        s=trajectory([event['seconds']],-3.,event['seconds'],.9,3.,.3,120.,.05,.01)
        self.assertGreater(s['mean'][0],s['surface'][0])
        self.assertAlmostEqual(float(potential(s['surface'][0],p)-3*.05+s['fast_voltage'][0]),2.5)
        e=energy_account(-3.,event['seconds'],1200.,.9,3.,.3,120.,.05,.01,p)
        self.assertLess(abs(e['residual_j']),1e-6)
        self.assertGreater(e['diffusion_heat_j'],0.)
        self.assertGreater(e['fast_heat_j'],0.)


if __name__=='__main__':unittest.main()
