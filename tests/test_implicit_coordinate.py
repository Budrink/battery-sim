import unittest

import numpy as np
from scipy.special import expit

from scripts.battery_models.implicit_coordinate import ImplicitCoordinate,CoordinateDomainError
from scripts.battery_models.scaled_optimizer import minimize_bounded_residual


class ImplicitCoordinateTests(unittest.TestCase):
    def test_target_stops_only_at_an_accepted_physical_point(self):
        visited=[]
        def target(point,error):
            visited.append(point.copy())
            return abs(error[0])<.1
        fit=minimize_bounded_residual(lambda x:np.array([x[0]-1]),lambda x:np.ones((1,1)),
            [0.],[-2.],[2.],max_steps=30,stop_when=target)
        self.assertTrue(fit.success)
        self.assertIn('not a stationarity claim',fit.message)
        self.assertLess(abs(fit.x[0]-1),.1)
        self.assertEqual(len(visited),2)
        np.testing.assert_array_equal(visited[-1],fit.x)

    def test_curved_stiff_valley_preserves_original_objective(self):
        def observable(p):return 3*expit(-1e6*(p[1]-p[0]**2))
        def objective(p):return np.array([observable(p)-2,p[0]-.5])
        start=np.array([.2,.04]);original=start.copy()
        transform=ImplicitCoordinate(observable,start,[0,0],[1,2],1,(0,3))
        def jacobian(x):
            p=transform.decode(x);s=observable(p)/3
            gradient=-3e6*s*(1-s)*np.array([-2*p[0],1])
            return transform.transform_jacobian(np.vstack([gradient,[1.,0.]]),gradient)
        fit=minimize_bounded_residual(lambda x:objective(transform.decode(x)),jacobian,
            transform.start,transform.search_lower,transform.search_upper,max_steps=5,
            parameter_metric='bounds',domain_exceptions=(CoordinateDomainError,))
        physical=transform.decode(fit.x)
        np.testing.assert_allclose(objective(physical),0,atol=3e-7)
        np.testing.assert_array_equal(start,original)
        np.testing.assert_allclose(physical,[.5,.25-np.log(2)/1e6],atol=3e-7)

    def test_outside_physical_image_is_rejected_not_clipped(self):
        t=ImplicitCoordinate(lambda p:p[0]+p[1],[.5,.5],[0,0],[1,1],1,(0,2))
        with self.assertRaises(CoordinateDomainError):t.decode([.9,.1])
        np.testing.assert_allclose(t.decode([.3,.7]),[.3,.4],atol=1e-12)

    def test_jacobian_matches_independent_differences(self):
        t=ImplicitCoordinate(lambda p:p[0]*p[1],[2.,3.],[1.,1.],[4.,8.],1,(1.,32.))
        x=np.array([2.3,7.]);p=t.decode(x)
        def value(z):
            a,b=t.decode(z);return np.array([a*a+b,a*b*b])
        matrix=np.array([[2*p[0],1],[p[1]**2,2*p[0]*p[1]]])
        actual=t.transform_jacobian(matrix,[p[1],p[0]])
        numerical=np.column_stack([(value(x+1e-5*np.eye(2)[i])-value(x-1e-5*np.eye(2)[i]))/2e-5 for i in range(2)])
        np.testing.assert_allclose(actual,numerical,rtol=1e-8,atol=1e-8)

    def test_singular_coordinate_fails_explicitly(self):
        t=ImplicitCoordinate(lambda p:1.,[.5],[0],[1],0,(0,2))
        with self.assertRaises(CoordinateDomainError):t.transform_jacobian([[1.]],[0.])


if __name__=='__main__':unittest.main()
