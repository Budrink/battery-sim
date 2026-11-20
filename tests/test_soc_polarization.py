import unittest
import numpy as np
from scripts.battery_models.soc_polarization import state,resistance_basis
from scripts.battery_models.polarization import variable_resistance


class SOCPolarizationTests(unittest.TestCase):
    def test_recurrence_sensitivities_and_energy(self):
        t=np.array([0., .01, .01, 1., 10., 100., 1000.])
        i=np.array([-2., -2., 3., 3., 0., -1., 0.])
        b=resistance_basis(np.linspace(1.,0.,len(t)))
        p=np.log([.03,.02,.01,.008,1000.])
        v,j=state(t,i,b,p,-2.,60.)
        for k in range(len(p)):
            delta=np.zeros(len(p));delta[k]=1e-5
            numerical=(state(t,i,b,p+delta,-2.,60.)[0]-state(t,i,b,p-delta,-2.,60.)[0])/2e-5
            np.testing.assert_allclose(j[:,k],numerical,rtol=1e-5,atol=1e-10)
        r=np.exp(b@p[:-1]);c=np.exp(p[-1])
        account=variable_resistance(t,i,r[1:],c,v[0],'right_hold')
        np.testing.assert_allclose(account['voltage_v'],v,atol=1e-14)
        self.assertLess(abs(account['residual_j']).max(),1e-10)
        self.assertEqual(v[1],v[2])


if __name__=='__main__':unittest.main()
