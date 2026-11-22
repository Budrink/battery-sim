import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scripts.battery_models.thermal_maturation_sensitivity import Sensitivity
from scripts.battery_models.joint_exposure_derivative import evaluate
from scripts.battery_models.ncr_charge_excursions import exposure

def reference(co,f,dt):
 a,b,d0,ff,it,rp,w,k,g=co
 def rhs(t,y,forcing):
  D,B=y;q,c,fm,rm=forcing;A=1-D-B
  gen=((a/(D+B+d0)+b*(D+w*B)**g)*q+c*(1/(D+B+d0)+k*b/a*(D+w*B)**g))*A
  fix=ff*it*fm;rec=(1-ff)*it*(1-D)**rp*rm
  return [fix*B,gen-(fix+rec)*B]
 y=[0.,0.]
 for h,forcing in zip(dt,f):
  r=solve_ivp(lambda t,y:rhs(t,y,forcing),[0,h],y,method='DOP853',rtol=2e-12,atol=2e-14)
  assert r.success;y=r.y[:,-1]
 return y

class ThermalSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory()
        cls.solver=Sensitivity(Path(cls.folder.name)/'kernel')

    @classmethod
    def tearDownClass(cls):cls.folder.cleanup()

    def run_model(self,dt,f,df,co,dc):
        return self.solver.integrate(dt,f,df,co,dc,[len(dt)])

    def test_analytic_solution_and_independent_variable_forcing_derivatives(self):
        dt=np.array([10.]);f=np.array([[0.,.02,1.,1.]]);co=np.array([1.,0.,.2,.1,0.,2.,1.,1.,2.]);dc=np.zeros((9,2));dc[2,1]=1;df=np.zeros((1,4,2));df[0,1,0]=1
        out=self.run_model(dt,f,df,co,dc)[0];B=brentq(lambda b:-b-1.2*np.log1p(-b)-.2,0.,.99,xtol=1e-14)
        expected=np.array([10*(1-B)/(B+.2),np.log1p(-B)*(1-B)/(B+.2)])
        np.testing.assert_allclose(out[:2],[0.,B],atol=2e-10);np.testing.assert_allclose(out[4:],expected,rtol=2e-8)
        co=np.array([.7,4.,.08,.1,.3,2.4,.7,1.3,1.6]);dt=np.array([.2,.3,.4,.1,.8]);f=np.array([[.1,.01,1.,.7],[.4,.01,1.2,.8],[.05,.1,1.1,.9],[0.,.03,1.,1.],[.5,.02,.9,1.1]])
        dc=np.zeros((9,13));dc[:,:9]=np.eye(9);df=np.zeros((5,4,13));df[:,:,9:]=np.eye(4)[None,:,:]
        out=self.run_model(dt,f,df,co,dc)[0];ref=reference(co,f,dt);np.testing.assert_allclose(out[:2],ref,rtol=2e-8,atol=2e-10)
        deriv=np.stack([out[2:15],out[15:]],axis=0);numeric=[]
        for j in range(13):
         h=1e-6;direction=dc[:,j];forcing=df[:,:,j]
         if j==9: # includes zero charge forcing; a one-sided independent probe
          result=(-3*np.array(ref)+4*np.array(reference(co+h*direction,f+h*forcing,dt))-np.array(reference(co+2*h*direction,f+2*h*forcing,dt)))/(2*h)
         else:result=(np.array(reference(co+h*direction,f+h*forcing,dt))-np.array(reference(co-h*direction,f-h*forcing,dt)))/(2*h)
         numeric.append(result)
        numeric=np.array(numeric).T;np.testing.assert_allclose(deriv,numeric,rtol=2e-5,atol=5e-9)

    def test_float32_moments_use_double_arithmetic_and_smooth_gradient(self):
        rng=np.random.default_rng(21);n=17;dimension=3
        matrices=rng.normal(size=(n,dimension,dimension))*.1
        cov=matrices@np.swapaxes(matrices,1,2)
        compact=np.stack([cov[:,k,k] for k in range(dimension)]+
                         [cov[:,i,j] for i in range(dimension) for j in range(i+1,dimension)],axis=1)
        joint=dict(mean=rng.normal(size=(n,dimension)).astype('f4'),covariance=compact.astype('f4'),
                   weight=rng.uniform(.01,1,n).astype('f4'),row=np.arange(n)%4)
        coef=np.array([.5,-.4,2.3]);value,jac=evaluate(joint,coef,4,gradient=True)
        promoted={k:v.astype(float) if k!='row' else v for k,v in joint.items()}
        np.testing.assert_allclose(value,exposure(promoted,coef,4),rtol=2e-15)
        np.testing.assert_array_equal(value,evaluate(joint,coef,4))
        for k in range(dimension):
            left=coef.copy();right=coef.copy();left[k]-=1e-5;right[k]+=1e-5
            numeric=(evaluate(joint,right,4)-evaluate(joint,left,4))/2e-5
            np.testing.assert_allclose(jac[:,k],numeric,rtol=2e-9,atol=2e-9)

    def test_invalid_forcing_cannot_create_a_sensitivity_history(self):
        with self.assertRaisesRegex(ValueError,'Invalid sensitivity forcing'):
            self.solver.integrate([1.],[[-.1,0.,1.,1.]],np.zeros((1,4,1)),
                np.array([1,1,.1,.1,1,2,1,1,2]),np.zeros((9,1)),[1])
