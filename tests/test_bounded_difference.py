import unittest
import numpy as np
from scripts.battery_models.bounded_difference import jacobian


class BoundedDifferenceTests(unittest.TestCase):
    def test_second_order_interior_and_bounds(self):
        def residual(x):
            self.assertTrue(np.all(x>=0) and np.all(x<=2))
            return np.array([x[0]**2+3*x[1]**2,x[0]*x[1]])
        for x in ([.7,1.2],[0.,2.]):
            expected=[[2*x[0],6*x[1]],[x[1],x[0]]]
            np.testing.assert_allclose(jacobian(residual,[0,0],[2,2],central=True)(x),expected,atol=1e-10)

    def test_near_zero_and_upper_bound_with_solver_roundoff(self):
        def residual(x):
            self.assertTrue(np.all(x >= 0) and np.all(x <= 2))
            return np.round([3*x[0]+2*x[1], x[0]-4*x[1]], 9)
        result=jacobian(residual, [0,0], [2,2])([1e-12,2.])
        np.testing.assert_allclose(result, [[3,2],[1,-4]], atol=1e-5)
