import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.battery_models.diffusion_aging_model import FrozenDiffusionAging
from scripts.battery_models.maturation import reference


class FrozenModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.frozen=dict(parameters=[*np.log([.01,.5,.01]),2.,0.,np.log(.5),3.25,np.log(30.),np.log(.05),5.,2.,3.,1.,20.,4.],
            common=dict(ocv_parameters=[3.4,.6,.1,.05],surface_fraction=.3,fast_r_ohm=.02),
            tau_reference_s=30.,r_reference_ohm=.05,thermal_reference_coordinate=0.,
            initial_transport=True,thermal_transport=True,thermal_additive=True,
            generation_power=2.,shared_damage_transport=True)
        cls.model=FrozenDiffusionAging(cls.frozen,Path(cls.temp.name)/'kernel')

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_full_history_matches_independent_ode_and_preserves_inputs(self):
        dose=np.full((100,1),.001);case=dict(edges=np.linspace(0,10,101),dose=dose,voltage=np.array([3.7]),positions=np.array([0,50,100]))
        result=self.model.history(case,initial_tau_s=30.,initial_temperature_c=25.)
        expected=reference(self.frozen['parameters'][:6],case,recovery_power=2.,load_per_surviving=True)
        for key in ('persistent','labile','available'):
            np.testing.assert_allclose(result[key],expected[key],atol=1e-9,rtol=1e-7)
        np.testing.assert_array_equal(dose,np.full((100,1),.001))
        self.assertNotIn('_exposure_multiplier',case)
        self.assertTrue(np.all(np.diff(result['persistent'])>=0))
        np.testing.assert_allclose(result['persistent']+result['labile']+result['available'],1.,atol=2e-16)

    def test_recovery_changes_delivery_but_never_refunds_stock(self):
        result=self.model.discharge([.1,.1],[.3,.05],initial_tau_s=30.,initial_r_ohm=.05,
            initial_temperature_c=25.,temperature_c=25.,current_a=-3.25,initial_voltage_v=4.15)
        np.testing.assert_array_equal(result['parameters'][:,0],np.full(2,3.25*.9))
        self.assertLess(result['capacity_ah'][0],result['capacity_ah'][1])
        self.assertTrue(np.all(result['capacity_ah']<result['parameters'][:,0]))
        self.assertTrue(np.all(result['event']=='voltage_cutoff'))

    def test_initial_thermal_characterization_and_fitted_power(self):
        frozen=dict(self.frozen,generation_power=3.5)
        model=FrozenDiffusionAging(frozen,Path(self.temp.name)/'power-kernel')
        case=dict(edges=np.linspace(0,2,21),dose=np.full((20,1),.001),
            voltage=np.array([3.7]),positions=np.array([0,20]))
        result=model.history(case,initial_tau_s=45.,initial_temperature_c=40.)
        multiplier=(45./30.*np.exp(-20.*(298.15/313.15-1.)))**frozen['parameters'][12]
        expected=reference(frozen['parameters'][:6],dict(case,dose=case['dose']*multiplier),
            recovery_power=2.,load_per_surviving=True,generation_power=3.5)
        self.assertAlmostEqual(result['exposure_multiplier'],multiplier)
        for key in ('persistent','labile','available'):
            np.testing.assert_allclose(result[key],expected[key],atol=1e-9,rtol=1e-7)

    def test_external_parameter_mutation_cannot_change_frozen_model(self):
        self.assertIsNot(self.model.frozen,self.frozen)
        self.assertIsNot(self.model.frozen['parameters'],self.frozen['parameters'])


if __name__=='__main__':unittest.main()
