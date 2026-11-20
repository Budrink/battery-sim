import unittest
import numpy as np
from scipy.optimize import least_squares
from scripts.hg2.model import healthy, capacity_residuals, resistance_prediction, EPSILON_MAX

class Calibration(unittest.TestCase):
    def fixture(self):
        cases=[]
        truth=np.array([.0002,.0001,.0003,.0004,.0008])
        for group in range(4):
            for charging in (0.,1.,4.):
                days=np.linspace(0,300,25)
                c=dict(group=group,days=days,nominal_charges=charging*days**1.1,
                       pulse_days=days,pulse_nominal_charges=charging*days**1.1,
                       split='fit',initial_capacity=3.,initial_resistance=.018)
                c['capacity']=3*healthy(truth,c);cases.append(c)
        return truth,cases

    def test_recovers_known_charge_and_calendar_rates(self):
        truth,cases=self.fixture()
        answer=least_squares(lambda p:capacity_residuals(p,cases),np.full(5,.0001),
                             bounds=(np.zeros(5),[EPSILON_MAX]+[.005]*4),
                             x_scale='jac',gtol=1e-12,ftol=1e-12,xtol=1e-12)
        np.testing.assert_allclose(answer.x,truth,rtol=1e-7,atol=1e-10)

    def test_holdout_never_contributes_to_fit(self):
        truth,cases=self.fixture();reference=capacity_residuals(truth,cases)
        held=dict(cases[0],split='holdout_cell',capacity=np.full(25,10000.))
        np.testing.assert_array_equal(reference,capacity_residuals(truth,cases+[held]))

    def test_finite_inventory_and_passive_resistance(self):
        truth,cases=self.fixture();c=cases[-1]
        h=healthy(truth,c)
        self.assertTrue(np.all((h>0)&(h<=1)))
        r=resistance_prediction(truth,.2,c)
        self.assertTrue(np.all(r>=c['initial_resistance']))
        np.testing.assert_allclose(resistance_prediction(truth,1.,c),.018)
        self.assertLessEqual(-np.expm1(-EPSILON_MAX),.00100000000001)

if __name__=='__main__':unittest.main()
