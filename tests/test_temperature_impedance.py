import unittest
import numpy as np

from scripts.battery_models.characterization import SOC
from scripts.battery_models.electrical_campaign import row
from scripts.battery_models.temperature_impedance import evaluate, solve
from scripts.battery_models.pf_history_audit import timestamp


class TemperatureImpedanceTests(unittest.TestCase):
    def test_nonlinear_fast_drop_remains_passive_and_is_recoverable(self):
        t=np.arange(0.,1801.)
        i=np.array([-6.,-2.,0.,1.,3.])[(t//17).astype(int)%5]
        trace=dict(time=t,current=i,ah=np.r_[0.,np.cumsum(i[1:])/3600],
                   temperature_c=-10+5*np.sin(t/157),voltage=np.zeros(len(t)))
        model=dict(electrical_model='measured_shell_temperature_fixed_capacitance',
            c20_discharge_capacity_ah=3.,ocv_v=(3+SOC).tolist(),r0_ohm=[.04]*len(SOC),
            temperature_reference_c=-10.,r0_alpha_per_k=.06,r1_reference_ohm=.03,
            r1_alpha_per_k=.04,polarization_capacitance_f=600.,instantaneous_current_scale_a=.7)
        metrics,v=evaluate(model,trace)
        self.assertGreater(metrics['instantaneous_heat_right_endpoint_j'],0.)
        trace['voltage']=v
        seed=dict(c20_discharge_capacity_ah=3.,ocv_v=(3+SOC).tolist(),r0_ohm=[.03]*len(SOC),
                  r1_ohm=.03,tau_s=18.,polarization_capacitance_f=600.,instantaneous_current_scale_a=1.)
        r=row('synthetic',trace);r['weight']=1.
        fitted=solve([r],seed,False,True);result,_=evaluate(fitted,trace)
        self.assertLess(result['voltage_rmse_v'],.0005)
        self.assertAlmostEqual(fitted['instantaneous_current_scale_a'],.7,delta=.1)

    def test_sparse_cc_is_valid_by_duration_not_logger_frequency(self):
        t=np.arange(60.,1441.,60.)
        result=row('sparse CC',dict(time=t,current=np.full(len(t),-10.)))
        self.assertTrue(np.any(result['check']))
        self.assertTrue(np.any(~result['check']))

    def test_calendar_midnight(self):
        self.assertEqual(timestamp('6/8/2017'),timestamp('6/8/2017 12:00:00 AM'))
        self.assertEqual(timestamp('6/8/2017')-timestamp('6/7/2017 11:59:59 PM'),1.)

    def test_temperature_fit_recovers_voltage_and_finite_energy(self):
        t=np.arange(0.,1801.)
        i=np.where((t//11)%3==0,-2.,np.where((t//37)%2==0,1.,0.))
        trace=dict(time=t,current=i,ah=np.r_[0.,np.cumsum(i[1:])/3600],
                   temperature_c=-10+5*np.sin(t/157),voltage=np.zeros(len(t)))
        model=dict(electrical_model='measured_shell_temperature_fixed_capacitance',
            c20_discharge_capacity_ah=3.,ocv_v=(3+SOC).tolist(),r0_ohm=[.02]*len(SOC),
            temperature_reference_c=-10.,r0_alpha_per_k=.06,r1_reference_ohm=.03,
            r1_alpha_per_k=.04,polarization_capacitance_f=600.)
        metrics,v=evaluate(model,trace,-2.,60.)
        self.assertGreater(metrics['rc_resistor_heat_j'],0.)
        self.assertLess(metrics['rc_max_interval_residual_j'],1e-10)
        self.assertAlmostEqual(metrics['rc_work_j'],metrics['rc_resistor_heat_j']+metrics['rc_storage_change_j'],places=9)
        trace['voltage']=v
        seed=dict(c20_discharge_capacity_ah=3.,ocv_v=(3+SOC).tolist(),r0_ohm=[.02]*len(SOC),
                  r1_ohm=.03,tau_s=18.,polarization_capacitance_f=600.)
        r=row('synthetic',trace,-2.,60.);r['weight']=1.
        fitted=solve([r],seed);result,_=evaluate(fitted,trace,-2.,60.)
        self.assertLess(result['voltage_rmse_v'],.0002)
        self.assertAlmostEqual(fitted['r0_alpha_per_k'],.06,delta=.002)
        self.assertAlmostEqual(fitted['r1_alpha_per_k'],.04,delta=.002)


if __name__=='__main__':unittest.main()
