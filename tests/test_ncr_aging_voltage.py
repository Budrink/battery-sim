import unittest
import numpy as np
from scripts.battery_models.charge_diffusion import trajectory, voltage
from scripts.battery_models.ncr_aging_voltage import residual


class AgingVoltageTests(unittest.TestCase):
    def test_matches_charge_conserving_circuit_and_reports_domain(self):
        common=dict(ocv_parameters=[3.3,.8,.02,.005],surface_fraction=.3,fast_r_ohm=.04)
        t=np.r_[2500*np.array([.1,.3,.5,.7,.9,.97]),2500+np.array([30,120,600,1100])]
        state=trajectory(t,-3.,2500,1.,3.25,.3,35.,.05,.04)
        observed=dict(rows=[dict(index=0,time_s=t,duration_s=2500,voltage_v=voltage(state,common['ocv_parameters'],.05))])
        case=dict(initial_soc=np.array([1.]),observations=dict(rows=[dict(current_a=-3.)]))
        predicted=dict(parameters=np.array([[3.25,np.log(35),np.log(.05)]]))
        errors,audit=residual(observed,case,predicted,common)
        np.testing.assert_allclose(errors,0,atol=1e-12)
        self.assertEqual(audit['max_domain_violation'],0)
        predicted['parameters'][0,0]=1.
        errors,audit=residual(observed,case,predicted,common)
        self.assertGreater(audit['max_domain_violation'],0)
        self.assertGreater(np.linalg.norm(errors),1)

    def test_fixed_early_window_preserves_late_audit(self):
        common=dict(ocv_parameters=[3.3,.8,.02,.005],surface_fraction=.3,fast_r_ohm=.04)
        times=np.r_[2500*np.array([.1,.3,.5,.7,.9,.97]),2500+np.array([30,120,600,1100])]
        state=trajectory(times,-3.,2500,1.,3.25,.3,35.,.05,.04)
        volts=voltage(state,common['ocv_parameters'],.05)
        volts[5:]+=.7
        observed=dict(rows=[dict(index=0,time_s=times,duration_s=2500,voltage_v=volts)])
        case=dict(initial_soc=np.array([1.]),observations=dict(rows=[dict(current_a=-3.)]))
        predicted=dict(parameters=np.array([[3.25,np.log(35),np.log(.05)]]))
        errors,audit=residual(observed,case,predicted,common,precutoff_only=True)
        np.testing.assert_allclose(errors,0,atol=1e-12)
        self.assertGreater(audit['rest_rmse_v'],.69)
