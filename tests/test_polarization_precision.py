import unittest
import numpy as np
from scipy.integrate import quad
from scripts.battery_models.polarization import variable_resistance


class PolarizationPrecision(unittest.TestCase):
    def test_short_linear_ramps_remain_passive_and_close_energy(self):
        r=.02; c=5000.; tau=r*c
        for x in (1e-12,1e-9,1e-6,1e-3,.05,.1,.11,1.,100.):
            dt=x*tau; i0=-3.; di=7.; v0=.03
            acc=variable_resistance([0.,dt],[i0,i0+di],[r],c,initial_v=v0)
            def voltage(f):
                z=x*f; gain=-np.expm1(-z)
                ramp=(z/2-z*z/6+z**3/24-z**4/120) if z<1e-4 else 1-gain/z
                return v0*np.exp(-z)+r*(i0*gain+di*f*ramp)
            reference=quad(lambda f:dt*voltage(f)**2/r,0,1,epsabs=1e-12,epsrel=1e-12)[0]
            self.assertGreaterEqual(acc['resistor_heat_j'][0],0.)
            self.assertAlmostEqual(acc['resistor_heat_j'][0],reference,delta=max(1e-12,reference*1e-8))
            self.assertLess(abs(acc['residual_j'][0]),max(1e-11,reference*1e-8))


if __name__=='__main__':unittest.main()
