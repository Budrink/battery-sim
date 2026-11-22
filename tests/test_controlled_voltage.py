import tempfile
from pathlib import Path
import unittest
import numpy as np
from scripts.battery_models.charge_diffusion import potential,cutoff
from scripts.battery_models.thermal_charge_diffusion import Circuit
from scripts.battery_models.controlled_voltage import predict,linear_integral,integrated_residual


class ControlledVoltageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory();cls.circuit=Circuit(Path(cls.folder.name)/'kernel')

    @classmethod
    def tearDownClass(cls):cls.folder.cleanup()

    def case(self,source_stop,three=False):
        time=np.arange(0.,6001.,2.)
        common=dict(surface_fraction=.3,fast_r_ohm=.05,ocv_parameters=[3.5,.7,.08,.005])
        electrical=dict(common=common,theta_tau=20.,theta_r=4.,age_temperature_law='shared',additive_age_transport=True,
            cells={'a':dict(tau_25_s=40.,r_25_ohm=.04)})
        if three:electrical.update(slow_ratio=10.,deep_fraction=.3)
        row=dict(cell='a',full_time=time,full_current=np.where(time<=source_stop,-3.,0.),
            full_temperature=np.full(time.shape,25.),duration_s=source_stop,
            initial_v=potential(.99,common['ocv_parameters']),selected=np.arange(len(time)))
        return row,electrical

    def test_original_clock_own_switch_and_charge_ledger(self):
        for source_stop in (2000.,4500.):
            row,e=self.case(source_stop)
            result=predict(self.circuit,row,[3.3,np.log(40.),np.log(.04)],e)
            expected=cutoff(-3.,.99,3.3,.3,40.,.04,.05,e['common']['ocv_parameters'])
            self.assertAlmostEqual(result['event']['capacity_ah'],expected['capacity_ah'],places=6)
            self.assertAlmostEqual(result['charge_ah'],expected['capacity_ah'],places=6)
            switch=result['switch_index'];state=result['state'];t=result['time']
            self.assertEqual(t[switch],t[switch+1])
            self.assertTrue(np.all(result['current'][switch+1:]==0.))
            for key in ('mean','surface','bulk','fast'):
                self.assertEqual(state[key][switch],state[key][switch+1])
            self.assertLess(state['fast'][switch],-.01)
            np.testing.assert_allclose(state['fast'][switch+1:],state['fast'][switch]*np.exp(-(t[switch+1:]-t[switch])/3),atol=2e-16)
            np.testing.assert_allclose(state['mean'][switch:],state['mean'][switch],atol=0)
            self.assertEqual(len(result['voltage']),len(row['selected']))
            self.assertTrue(np.isfinite(result['voltage']).all())
            self.assertGreaterEqual(result['minimum_charge_fraction'],0.)
            self.assertLessEqual(result['maximum_charge_fraction'],1.)

    def test_three_volume_rest_retains_modes_and_charge_with_measured_temperature(self):
        row,e=self.case(4500.,three=True)
        row['full_temperature']=25+10*row['full_time']/6000
        result=predict(self.circuit,row,[3.3,np.log(140.),np.log(.1)],e)
        state=result['state'];switch=result['switch_index'];fractions=state['fractions']
        mean=sum(fractions[i]*state[k] for i,k in enumerate(('surface','bulk','deep')))
        np.testing.assert_allclose(mean,state['mean'],atol=3e-16)
        for key in ('surface','bulk','deep','fast'):
            self.assertEqual(state[key][switch],state[key][switch+1])
        self.assertGreater(abs(state['surface'][switch]-state['deep'][switch]),.01)
        self.assertLess(abs(state['surface'][-1]-state['deep'][-1]),abs(state['surface'][switch]-state['deep'][switch]))
        self.assertLess(abs(result['charge_ledger_error_ah']),1e-10)

    def test_integral_retains_a_sharp_switch_and_linear_segments(self):
        # y=t before t=2, then jumps by3; its primitive remains continuous.
        time=np.array([0.,1.,2.,2.,3.,4.]);value=time+np.array([0.,0.,0.,3.,3.,3.])
        points=np.array([0.,.25,1.5,2.,2.1,3.8,4.])
        expected=points**2/2+3*np.maximum(points-2,0)
        np.testing.assert_allclose(linear_integral(time,value,points),expected,atol=1e-14)

    def test_residual_scores_switch_motion_on_fixed_clock(self):
        # A unit jump crosses a sample at1 without shifting the observations.
        # Its fixed interval[.5,1.5] integral changes continuously by-delta.
        source=np.array([0.,1.,2.])
        row=dict(full_time=source,full_voltage=np.zeros(3),selected=np.arange(3),duration_s=1.,
                 loaded=np.array([True,True,False]),rest=np.array([False,False,True]))
        def evaluate(stop):
            times=np.sort(np.r_[source,stop,stop]);values=(times>stop).astype(float)
            values[np.searchsorted(times,stop,side='right')-1]=1.
            return integrated_residual(row,dict(time=times,full_voltage=values),minimum_interval_s=0.)
        difference=evaluate(1.001)-evaluate(.999)
        np.testing.assert_allclose(difference,[0.,-.002/np.sqrt(2),0.],atol=1e-14)

    def test_overlap_criterion_excludes_different_requested_currents_only(self):
        times=np.array([0.,.5,.5,1.,1.,1.1,2.])
        row=dict(full_time=np.array([0.,.5,1.,1.1,2.]),full_voltage=np.zeros(5),
                 selected=np.arange(5),duration_s=1.)
        replay=dict(time=times,full_voltage=np.array([0.,0.,1.,1.,0.,0.,0.]),event={'seconds':.5})
        full=integrated_residual(row,replay,minimum_interval_s=0.)
        overlap=integrated_residual(row,replay,minimum_interval_s=0.,phase_overlap=True)
        self.assertGreater(np.linalg.norm(full),.1)
        np.testing.assert_allclose(overlap,0.,atol=1e-14)
        # Common-rest discrepancy must still be scored on its absolute clock.
        replay['full_voltage'][-1]=1.
        self.assertGreater(np.linalg.norm(integrated_residual(row,replay,minimum_interval_s=0.,phase_overlap=True)),.1)


if __name__=='__main__':unittest.main()
