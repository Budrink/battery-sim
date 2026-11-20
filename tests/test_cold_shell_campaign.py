import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from battery_models.cold_shell_campaign import electrical,simulate
from battery_models.polarization import variable_resistance
from tests.test_cell_thermal import CYL


class ColdShellTest(unittest.TestCase):
    def test_rc_energy_and_no_observed_temperature_feedback(self):
        t=np.linspace(0,100,101);i=np.r_[0.,np.full(100,-2.)]
        a=dict(time=t,current=i,temperature_c=np.zeros(101),ah=np.r_[0.,np.cumsum(i[1:])/3600])
        row=dict(trace=a,soc=1+a['ah']/3,nominal_c=0.,initial_current_a=0.,initial_elapsed_s=0.,ambient_k=273.15)
        model=dict(soc=[0.,1.],ocv_v=[3.,4.2],r0_ohm=[.03,.03],r1_ohm=.02,polarization_capacitance_f=1000.)
        out=electrical(model,row,np.full(101,273.15),np.zeros(5))
        exact=variable_resistance(t,i,np.full(100,.02),1000.,interpolation='right_hold')
        np.testing.assert_allclose(out['heat_j'],.03*i[1:]**2+exact['resistor_heat_j'],atol=1e-12)
        thermal=dict(geometry=CYL,thermal_parameters=np.r_[np.log([2e6,1.,20.]),np.zeros(5)].tolist())
        first=simulate(np.log(20.),row,model,thermal,layers=6)
        a['temperature_c'][1:]=1000.
        second=simulate(np.log(20.),row,model,thermal,layers=6)
        np.testing.assert_array_equal(first['shell_k'],second['shell_k'])
        self.assertLess(max(abs(first['residual_j'])),1e-8)
        self.assertLess(first['electrical']['rc_residual_j'],1e-10)


if __name__=='__main__':unittest.main()
