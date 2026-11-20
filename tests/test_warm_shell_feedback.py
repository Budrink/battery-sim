import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from battery_models.warm_shell_feedback import simulate,electrical
from tests.test_cell_thermal import CYL


class CoupledShellTest(unittest.TestCase):
    def test_later_surface_targets_do_not_drive_predictor(self):
        t=np.linspace(0,100,101);i=np.r_[0.,np.full(100,3.)]
        a=dict(time=t,current=i,soc=np.full(101,.5),temperature_c=np.full(101,25.))
        row=dict(trace=a,geometry=CYL,ambient_k=298.15)
        model=dict(soc=[0.,1.],reference_temperature_k=298.15,r0_reference_ohm=[.02,.02],
            r0_alpha_per_k=[.02,.02],r1_reference_ohm=.01,r1_alpha_per_k=.02,capacitance_f=1000.,ocv_reference_v=[3.,4.])
        p=np.r_[np.log([2e6,1.,15.]),np.full(5,.1)]
        before,_=simulate(p,row,model,layers=6)
        a['temperature_c'][1:]=1000.
        after,_=simulate(p,row,model,layers=6)
        np.testing.assert_array_equal(before['shell_k'],after['shell_k'])
        np.testing.assert_array_equal(before['electrical']['voltage_v'],after['electrical']['voltage_v'])
        self.assertLess(max(abs(before['residual_j'])),1e-8)
        self.assertLess(before['electrical']['rc_residual_j'],1e-8)

    def test_ohmic_heat_uses_same_positive_resistance_as_voltage(self):
        t=np.array([0.,1.,2.]);i=np.ones(3);a=dict(time=t,current=i,soc=np.full(3,.5))
        model=dict(soc=[0.,1.],reference_temperature_k=298.15,r0_reference_ohm=[.02,.02],
            r0_alpha_per_k=[.02,.02],r1_reference_ohm=.01,r1_alpha_per_k=.02,capacitance_f=1000.,ocv_reference_v=[3.,4.])
        cold=electrical(model,a,np.full(3,298.15),np.zeros(5))
        hot=electrical(model,a,np.full(3,318.15),np.zeros(5))
        np.testing.assert_allclose(hot['ohmic_heat_j'],cold['ohmic_heat_j']*np.exp(-.4))
        self.assertTrue(np.all(hot['heat_j']>=0))


if __name__=='__main__':unittest.main()
