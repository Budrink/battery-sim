import tempfile
from pathlib import Path
import unittest
import numpy as np

from scripts.battery_models.charge_diffusion import potential
from scripts.battery_models.dynamic_charge_observation import predict, temperature_components
from scripts.battery_models.thermal_charge_diffusion import Circuit


class AgeTemperatureObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory()
        cls.circuit=Circuit(Path(cls.folder.name)/'kernel')

    @classmethod
    def tearDownClass(cls):cls.folder.cleanup()

    def case(self,temperature):
        t=np.linspace(0,100,1001)
        electrical=dict(common=dict(surface_fraction=.3,fast_r_ohm=0.,
            ocv_parameters=[3.5,.7,.08,.005]),theta_tau=20.,theta_r=4.,
            additive_age_transport=True,cells={'a':dict(tau_25_s=40.,r_25_ohm=.05)})
        row=dict(cell='a',initial_v=potential(.9,electrical['common']['ocv_parameters']),
            full_time=t,full_current=np.full(t.shape,-2.),
            full_temperature=np.full(t.shape,temperature),selected=np.arange(len(t)))
        return row,electrical

    def test_shared_activation_matches_closed_form_and_conserves_charge(self):
        for temperature in (5.,25.,45.):
            row,electrical=self.case(temperature);electrical['age_temperature_law']='shared'
            actual,bad,state=predict(self.circuit,row,[3.3,np.log(100.),np.log(.2)],electrical)
            t=row['full_time'];x=298.15/(temperature+273.15)-1
            tau=100*np.exp(20*x);f=.3;i=-2.;q=3.3
            mean=.9+i*t/(3600*q)
            delta=i*tau/(3600*q*f)*(1-np.exp(-t/tau))
            surface=mean+(1-f)*delta
            expected=potential(surface,electrical['common']['ocv_parameters'])+i*.2*np.exp(4*x)
            np.testing.assert_allclose(actual,expected,atol=2e-12)
            np.testing.assert_allclose(f*state['surface']+(1-f)*state['bulk'],mean,atol=1e-13)
            self.assertEqual(max(abs(bad)),0.)

    def test_fresh_and_reference_temperature_unchanged(self):
        for temperature,tau,resistance in ((25.,100.,.2),(5.,40.,.05),(45.,40.,.05)):
            row,electrical=self.case(temperature)
            old=predict(self.circuit,row,[3.3,np.log(tau),np.log(resistance)],electrical)[0]
            electrical['age_temperature_law']='shared'
            new=predict(self.circuit,row,[3.3,np.log(tau),np.log(resistance)],electrical)[0]
            np.testing.assert_allclose(new,old,atol=1e-13)

    def test_unknown_law_rejected(self):
        _,electrical=self.case(25.);electrical['age_temperature_law']='guess'
        with self.assertRaises(ValueError):temperature_components(electrical,'a')


if __name__=='__main__':unittest.main()
