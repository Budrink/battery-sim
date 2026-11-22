import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

from battery_models.recovery_spectrum import Spectrum
from battery_models.thermal_maturation import Simulator


class RecoverySpectrumTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory()
        cls.model=Spectrum(Path(cls.folder.name)/'spectrum')
        cls.legacy=Simulator(Path(cls.folder.name)/'legacy',shared_calendar_feedback=True,thermal_recovery=True)

    @classmethod
    def tearDownClass(cls):cls.folder.cleanup()

    def parameters(self):
        p=np.zeros(35);p[:3]=np.log([.02,1.2,.04]);p[4]=-2.;p[5]=np.log(2.)
        p[22]=1.4;p[23]=.6;p[24]=np.log(.7);p[31]=1.7
        return p

    def test_zero_width_matches_inherited_equations(self):
        p=self.parameters();dt=np.array([.2,1.,.03,3.,.6]);q=np.array([.1,0,.2,.03,0]);c=dt*.001
        fix=np.array([1,2,.7,1.2,.6]);rec=np.array([1,.8,2,.5,1.1])
        actual=self.model.integrate(p,dt,q,c,fix,rec,width=0,tolerance=1e-10)
        expected=self.legacy.integrate(p,dt,q,c,1e-10,fix,rec)
        for key in ('persistent','labile','available'):
            np.testing.assert_allclose(actual[key],expected[key],atol=2e-10,rtol=1e-8)

    def test_rest_exact_mixture_has_slowing_recovery(self):
        p=self.parameters();p[22]=0;dt=np.full(100,.1);width=np.log(10);initial=np.array([.1,.1,.2,.1])
        actual=self.model.integrate(p,dt,dt*0,dt*0,dt*0+1,dt*0+1,width=width,initial=initial,tolerance=1e-10)
        times=np.r_[0,np.cumsum(dt)];rates=np.exp(-p[5]+np.array([width,0,-width]))
        expected=initial[1:]*np.exp(-times[:,None]*rates)
        np.testing.assert_allclose(actual['cohorts'],expected,atol=1e-10,rtol=1e-8)
        np.testing.assert_allclose(actual['persistent'],initial[0]+expit(p[4])*(initial[1:].sum()-expected.sum(axis=1)),atol=1e-10)
        hazard=(expected*rates).sum(axis=1)/expected.sum(axis=1)
        self.assertTrue(np.all(np.diff(hazard)<0))

    def test_variable_forcing_against_independent_radau(self):
        p=self.parameters();dt=np.array([.4,2.,.2,1.]);q=np.array([.3,.01,0,.06]);cal=dt*.002
        fix=np.array([1,2,.5,1.2]);rec=np.array([.8,1.5,2,.7]);width=1.1
        actual=self.model.integrate(p,dt,q,cal,fix,rec,width=width,tolerance=1e-10)
        a,b,d0=np.exp(p[:3]);f=expit(p[4]);rates=np.exp(-p[5]+np.array([width,0,-width]));weights=np.array([.25,.5,.25])
        y=np.zeros(4);expected=[y.copy()]
        for h,charge,calendar,ft,rt in zip(dt,q,cal,fix,rec):
            def rhs(t,s):
                pp=s[0];ll=s[1:].sum();total=pp+ll;fb=(pp+p[23]*ll)**p[31]
                generation=((a/(total+d0)+b*fb)*charge/h+calendar/h*(1/(total+d0)+np.exp(p[24])*b/a*fb))*(1-total)
                fixed=f*rates*ft*s[1:];recovered=(1-f)*rates*rt*(1-pp)**p[22]*s[1:]
                return np.r_[fixed.sum(),weights*generation-fixed-recovered]
            y=solve_ivp(rhs,[0,h],y,method='Radau',rtol=2e-11,atol=1e-13).y[:,-1];expected.append(y.copy())
        np.testing.assert_allclose(np.c_[actual['persistent'],actual['cohorts']],expected,atol=2e-10,rtol=1e-8)
        refined=self.model.integrate(p,np.repeat(dt/20,20),np.repeat(q/20,20),
            np.repeat(cal/20,20),np.repeat(fix,20),np.repeat(rec,20),width=width,tolerance=1e-10)
        np.testing.assert_allclose(actual['cohorts'],refined['cohorts'][::20],atol=2e-10,rtol=1e-8)
        self.assertTrue(np.all(np.diff(actual['persistent'])>=0))
        self.assertGreaterEqual(actual['available'].min(),0)
        np.testing.assert_allclose(actual['available']+actual['persistent']+actual['labile'],1,atol=3e-16)

    def test_rejects_invalid_input_without_clipping(self):
        p=self.parameters()
        for width in (-.1,np.nan,np.log(101)):
            with self.assertRaises(ValueError):self.model.integrate(p,[1],[0],[0],[1],[1],width=width)
        with self.assertRaises(ValueError):self.model.integrate(p,[1],[0],[0],[1],[1],width=1,initial=[0,.5,.5,.1])


if __name__=='__main__':unittest.main()
