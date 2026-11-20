import unittest
import numpy as np
from scripts.battery_models.frozen_e66_validation import simulate


class E66ValidationTests(unittest.TestCase):
    def test_two_branches_preserve_prehistory_and_total_energy(self):
        t=np.array([0.,.01,1.,10.,100.]);i=np.full(len(t),-65.)
        ah=-65*(t+2)/3600;soc=1+ah/65
        model=dict(soc=[0.,1.],ocv_v=[3.,4.],r0_ohm=[.001,.001],c20_discharge_capacity_ah=65.,
            rc_branches=[dict(tau_s=1.,resistance_ohm=.001,capacitance_f=1000.),
                         dict(tau_s=100.,resistance_ohm=.002,capacitance_f=50000.)])
        expected=3+soc-.065-.065*(1-np.exp(-(t+2)))-.13*(1-np.exp(-(t+2)/100))
        trace=dict(time=t,current=i,ah=ah,voltage=expected,temperature_c=np.full(len(t),25.))
        m,v,_,rc=simulate(model,trace)
        np.testing.assert_allclose(v,expected,atol=1e-13)
        self.assertLess(m['rc_residual_j'],1e-10)
        self.assertAlmostEqual(float(rc['branch_work_j'].sum()),float(rc['resistor_heat_j'].sum()+rc['capacitor_energy_j'][-1]-rc['capacitor_energy_j'][0]),places=9)

    def test_cc_prehistory_and_current_integrated_soc(self):
        model=dict(soc=[0.,1.],ocv_v=[3.,4.],r0_ohm=[.001,.001],r1_ohm=.002,
                   tau_s=10.,polarization_capacitance_f=5000.,c20_discharge_capacity_ah=65.)
        t=np.array([0.,1.,10.,100.]);current=np.full(4,-65.)
        ah=-65*(t+2)/3600;soc=1+ah/65
        expected=3+soc-.065-.13*(1-np.exp(-(t+2)/10))
        trace=dict(time=t,current=current,ah=ah,voltage=expected,temperature_c=np.full(4,25.))
        metrics,v,predicted_soc,rc=simulate(model,trace)
        np.testing.assert_allclose(v,expected,atol=1e-14)
        np.testing.assert_allclose(predicted_soc,soc,atol=1e-14)
        self.assertAlmostEqual(metrics['initial_elapsed_s'],2.)
        self.assertLess(metrics['rc_residual_j'],1e-10)
        changed=dict(trace,ah=np.array([ah[0],0.,10.,-10.]))
        altered,v2,soc2,_=simulate(model,changed)
        np.testing.assert_array_equal(v2,v);np.testing.assert_array_equal(soc2,predicted_soc)
        self.assertGreater(altered['counter_error_ah'],9.)


if __name__=='__main__':unittest.main()
