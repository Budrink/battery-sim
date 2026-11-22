import unittest
import numpy as np
from scripts.battery_models.residual_chain import ResidualTangent


class ResidualChainTests(unittest.TestCase):
    def test_variable_length_blocks_match_independent_chain_derivative(self):
        def coordinates(x):return np.array([[np.exp(x[0]),x[1]**2],[x[0]+x[1],x[0]*x[1]]])
        def observation(j,p):
            a,b=p
            return np.array([a*a+3*b,2*a*b]) if j==0 else np.array([np.sin(a),b*b,a+b])
        x=np.array([.2,.7]);center=coordinates(x)
        tangent=ResidualTangent.build(center,observation,relative_step=1e-5)
        expected=np.concatenate([observation(i,p) for i,p in enumerate(center)])
        np.testing.assert_allclose(tangent.apply(center),expected,atol=0)
        for axis in range(2):
            h=1e-6;left=x.copy();right=x.copy();left[axis]-=h;right[axis]+=h
            actual=(tangent.apply(coordinates(right))-tangent.apply(coordinates(left)))/(2*h)
            exact=(np.concatenate([observation(i,p) for i,p in enumerate(coordinates(right))])-
                   np.concatenate([observation(i,p) for i,p in enumerate(coordinates(left))]))/(2*h)
            np.testing.assert_allclose(actual,exact,rtol=1e-7,atol=2e-9)

    def test_changed_residual_shape_refused(self):
        with self.assertRaises(ValueError):
            ResidualTangent.build([[1.,2.]],lambda _,p:np.ones(2 if p[0]==1 else 3))


if __name__=='__main__':unittest.main()
