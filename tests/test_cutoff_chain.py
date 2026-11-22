import tempfile
from pathlib import Path
import unittest

import numpy as np

from scripts.battery_models.cutoff_chain import CutoffTangent
from scripts.battery_models.thermal_charge_diffusion import Circuit, conditional_cutoff


class CutoffChainTests(unittest.TestCase):
    def test_second_order_removes_quadratic_bias(self):
        point=np.array([[.7,1.2]])
        tangent=CutoffTangent.build(point,lambda _,p:p[0]**2+3*p[1]**2,second_order=True)
        np.testing.assert_allclose(tangent.slopes,[[1.4,7.2]],atol=1e-10)

    def test_chain_derivative_matches_independent_physical_event_differences(self):
        with tempfile.TemporaryDirectory() as folder:
            circuit=Circuit(Path(folder)/'kernel')
            time=np.linspace(0,2500,501);current=np.full(len(time),-3.)
            temperature=20+10*time/2500
            def delivered(_,point):
                q,log_tau,log_r=point
                params=dict(capacity=q,fraction=.3,tau_25=np.exp(log_tau),theta_tau=20.,fast_r=.02,initial_soc=.99,slow_ratio=12.,deep_fraction=.2)
                result=conditional_cutoff(circuit,time,current,temperature,2500,params,[3.5,.7,.08,.005],np.exp(log_r),4.)
                self.assertTrue(result['valid_domain'])
                return result['capacity_ah']
            point=np.array([3.3,np.log(80),np.log(.05)])
            tangent=CutoffTangent.build(point[None,:],delivered,second_order=True)
            np.testing.assert_allclose(tangent.apply(point[None,:]),[delivered(0,point)],atol=0)
            mapping=np.array([[.2,-.1],[.3,.2],[-.1,.25]])
            chain=tangent.slopes[0]@mapping
            step=5e-4
            direct=np.array([(delivered(0,point+step*mapping[:,j])-delivered(0,point-step*mapping[:,j]))/(2*step) for j in range(2)])
            np.testing.assert_allclose(chain,direct,rtol=2e-3,atol=2e-5)
            far=point+np.array([-.5,.8,.6])
            self.assertGreater(abs(tangent.apply(far[None,:])[0]-delivered(0,far)),1e-3)
