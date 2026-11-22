import unittest
import numpy as np
from scipy.optimize import least_squares
from scripts.battery_models.admissible_fit import AdmissibleResidual


class DomainError(ValueError):pass


class AdmissibleFitTests(unittest.TestCase):
    def test_trial_rejected_but_valid_solution_found(self):
        rejected=[]
        def residual(x):
            if x[0]>.81:raise DomainError('unsupported endpoint')
            return np.array([x[0]*x[0]-.64])
        fun=AdmissibleResidual(residual,(DomainError,),lambda x,e:rejected.append(x))
        result=least_squares(fun,[.15],jac=lambda x:np.array([[2*x[0]]]),x_scale='jac')
        self.assertTrue(result.success);self.assertAlmostEqual(result.x[0],.8,places=5)
        self.assertTrue(rejected)
        self.assertTrue(all(x[0]>.81 for x in rejected))

    def test_initial_and_unrelated_failures_are_not_masked(self):
        def invalid(x):raise DomainError('bad initial')
        with self.assertRaises(DomainError):AdmissibleResidual(invalid,(DomainError,),lambda x,e:None)([0.])
        def broken(x):
            if x[0]:raise RuntimeError('numerical bug')
            return [0.,1.]
        f=AdmissibleResidual(broken,(DomainError,),lambda x,e:None);f([0.])
        with self.assertRaises(RuntimeError):f([1.])
