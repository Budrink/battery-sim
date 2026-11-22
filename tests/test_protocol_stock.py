import tempfile
import unittest
import json
from pathlib import Path
import numpy as np
from scripts.battery_models import protocol_stock as law
from scripts.battery_models.thermal_maturation import Simulator


class ProtocolStockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.sim = Simulator(Path(cls.folder.name)/'kernel',age_structured=False)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_irreversible_analytical_integral(self):
        # b negligible: x=[-(1+d0)*log(1-D)-D]/a, exact separated ODE.
        p = [np.log(.2),-40.,np.log(.1),2.]
        c = dict(time=np.linspace(0,10,31),dose=np.linspace(0,2,31),capacity=np.ones(31))
        q,state = law.trajectory(self.sim,p,c,tolerance=1e-10)
        d = 1-q;a=.02;d0=.1
        recovered = (-(1+d0)*np.log1p(-d)-d)/a
        np.testing.assert_allclose(recovered,c['dose'],atol=2e-8,rtol=2e-8)
        self.assertTrue(np.all(np.diff(q)<=0))

    def test_recovery_rest_preserves_stocks_and_persistent_damage(self):
        c=dict(time=np.array([0.,5.,10.,30.]),dose=np.array([0.,1.,1.,1.]),capacity=np.ones(4))
        p=[np.log(.2),-5.,np.log(.1),2.,0.,np.log(4.)]
        q,s=law.trajectory(self.sim,p,c,True)
        self.assertGreater(q[-1],q[1])
        self.assertTrue(np.all(np.diff(s['persistent'])>=0))
        np.testing.assert_allclose(s['available']+s['labile']+s['persistent'],1,atol=1e-14)
        result=law.qualify(self.sim,dict(parameters=p,reversible=True),c)
        self.assertTrue(result['passed'])
        json.dumps(result, allow_nan=False)

    def test_irreversible_result_independent_of_nominal_time_unit(self):
        p=[-2.,0.,-3.,2.]
        c=dict(time=np.array([0.,1.,2.]),dose=np.array([0.,.5,1.]))
        q,_=law.trajectory(self.sim,p,c)
        other,_=law.trajectory(self.sim,p,dict(c,time=c['time']*50))
        np.testing.assert_allclose(q,other,atol=1e-8)

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            law.trajectory(self.sim,[-2.,0.,-3.,2.],dict(time=np.array([0.,0.]),dose=np.array([0.,1.])))


if __name__=='__main__':
    unittest.main()
