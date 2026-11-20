import unittest
import json
import numpy as np
from scripts.hg2.thermal_fixture import fixture, sensor_temperature, SEED
from scripts.hg2.thermal_network import ThermalNetwork


class PhysicalThermalTests(unittest.TestCase):
    def test_seed_and_separate_casing(self):
        scene=fixture();seed=json.loads(SEED.read_text())['battery_models'][0]
        for key,value in seed['contents']['thermal'].items():
            self.assertEqual(scene['cells'][0]['thermal'][key],value)
        for key,value in seed['shell'].items():self.assertEqual(scene['shells'][0][key],value)
        self.assertEqual(scene['cells'][0]['geometry']['kind'],'cylinder')
        self.assertTrue(all('HG2:case:' in b['port_id'] for b in scene['boundaries']))
        self.assertNotIn('gas_network',scene)

    def test_actual_sensor_rule(self):
        self.assertEqual(sensor_temperature(300,302),301)
        self.assertEqual(sensor_temperature(300,303),301.5)
        self.assertEqual(sensor_temperature(300,304),304)

    def test_exact_ramped_current_calorimetry(self):
        exported=dict(objects=[dict(id='HG2')],volumes=[dict(object=0,capacity_j_per_k=10.)],
                      links=[],max_final_relative_conductance_change=0.)
        n=ThermalNetwork(exported)
        times=np.array([0.,1.,2.]);currents=np.array([-2.,2.,0.])
        result=n.replay(times,currents,np.full(3,300.),.02,300.)
        self.assertAlmostEqual(result[-1,0],300.+.02*(8/3)/10,places=12)

    def test_single_body_newton_cooling(self):
        exported=dict(objects=[dict(id='HG2')],volumes=[dict(object=0,capacity_j_per_k=10.)],
                      links=[dict(a=0,b=-1,g_w_per_k=2.,series_resistance_k_per_w=0.)],
                      max_final_relative_conductance_change=0.)
        n=ThermalNetwork(exported)
        times=np.arange(6.)
        actual=n.replay(times,np.zeros(6),np.full(6,300.),.02,310.)[:,0]
        np.testing.assert_allclose(actual,300.+10.*np.exp(-times/5.),atol=1e-11)

    def test_signed_heat_ramp_calorimetry(self):
        exported=dict(objects=[dict(id='HG2')],volumes=[dict(object=0,capacity_j_per_k=10.)],
                      links=[],max_final_relative_conductance_change=0.)
        n=ThermalNetwork(exported)
        for times in (np.array([0.,1.,2.]), np.array([0.,.3,2.])):
            power=2.*times-1.
            result=n.replay_power(times,power,np.full(3,300.),300.)
            np.testing.assert_allclose(result[:,0],300.+(times**2-times)/10.,atol=1e-12)

    def test_linear_power_convection(self):
        exported=dict(objects=[dict(id='HG2')],volumes=[dict(object=0,capacity_j_per_k=10.)],
                      links=[dict(a=0,b=-1,g_w_per_k=2.,series_resistance_k_per_w=0.)],
                      max_final_relative_conductance_change=0.)
        n=ThermalNetwork(exported)
        t=np.arange(8.)
        actual=n.replay_power(t,2*t,np.full(len(t),300.),300.)[:,0]
        np.testing.assert_allclose(actual,300.+t-5.+5.*np.exp(-t/5.),atol=1e-11)

    def test_signed_source_and_boundary_energy_ledgers(self):
        exported=dict(objects=[dict(id='HG2'),dict(id='HG2:case:+x')],
                      volumes=[dict(object=0,capacity_j_per_k=35.),dict(object=1,capacity_j_per_k=3.)],
                      links=[dict(a=0,b=1,g_w_per_k=2.,series_resistance_k_per_w=.1),
                             dict(a=1,b=-1,g_w_per_k=1.,series_resistance_k_per_w=.2)],
                      max_final_relative_conductance_change=0.)
        n=ThermalNetwork(exported,contact_scale=2.,bath_scale=3.)
        t=np.array([0.,3.,8.,20.,60.])
        power=np.array([1.,-2.,0.,5.,0.]);bath=np.array([300.,301.,299.,302.,300.])
        temperature,ledger=n.replay_power(t,power,bath,300.,with_ledger=True)
        self.assertGreater(np.max(abs(ledger['boundary_out_j'])),1.)
        np.testing.assert_allclose(ledger['source_heat_j'][-1],np.trapz(power,t),atol=1e-12)
        np.testing.assert_allclose(ledger['residual_j'],0.,atol=2e-10)

    def test_projected_replay_and_chunk_continuity(self):
        names=['HG2','HG2:case:+x','HG2:case:-z']
        exported=dict(objects=[dict(id=n) for n in names],
                      volumes=[dict(object=j,capacity_j_per_k=c) for j,c in enumerate((35.,2.,1.))],
                      links=[dict(a=0,b=1,g_w_per_k=.2,series_resistance_k_per_w=0.),
                             dict(a=0,b=2,g_w_per_k=.1,series_resistance_k_per_w=0.),
                             dict(a=1,b=-1,g_w_per_k=.3,series_resistance_k_per_w=0.),
                             dict(a=2,b=-1,g_w_per_k=.1,series_resistance_k_per_w=0.)],
                      max_final_relative_conductance_change=0.)
        n=ThermalNetwork(exported);t=np.arange(20.)*30;power=np.sin(t/100.);bath=300.+t*.001
        full=n.replay_power(t,power,bath,300.)
        first=n.replay_power(t[:11],power[:11],bath[:11],300.,projected=True)
        second=n.replay_power(t[10:],power[10:],bath[10:],first['final_temperature_k'],projected=True)
        np.testing.assert_allclose(np.r_[first['core_k'][:-1],second['core_k']],n.face(full,'HG2'),atol=1e-11)
        np.testing.assert_allclose(second['sensor_k'],n.sensor(full)[10:],atol=1e-11)
        np.testing.assert_allclose(second['final_temperature_k'],full[-1],atol=1e-11)


if __name__=='__main__':unittest.main()
