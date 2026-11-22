import unittest
import numpy as np
from scripts.battery_models.scaled_optimizer import minimize_residual


class ScaledOptimizerTests(unittest.TestCase):
    def test_accepted_step_callback_cannot_mutate_optimizer(self):
        from scripts.battery_models.scaled_optimizer import minimize_bounded_residual
        saved=[]
        def record(point,details):
            saved.append((point.copy(),dict(details)))
            point[:]=99.;details['cost']=999.
        result=minimize_bounded_residual(lambda x:x-[.7],lambda x:np.eye(1),
            [0.],[-1.],[1.],10,on_step=record)
        self.assertTrue(saved)
        np.testing.assert_allclose(result.x,[.7],atol=1e-8)
        for point,details in saved:
            self.assertAlmostEqual(details['cost'],.5*float((point[0]-.7)**2))
        self.assertTrue(all(row['cost']<1. for row in result.step_history))

    def test_known_solution_with_six_orders_of_sensitivity(self):
        a=np.diag([.001,1000.]);target=np.array([1.,2.])
        result=minimize_residual(lambda x:a@(x-target),lambda x:a,
                                 [0.,0.],[-5.,-5.],[5.,5.],100)
        np.testing.assert_allclose(result.x,target,atol=1e-8)
        self.assertLess(result.cost,1e-16)

    def test_active_bounds_and_physical_parameter_coordinates(self):
        a=np.diag([.01,100.]);target=np.array([3.,-2.])
        result=minimize_residual(lambda x:a@(x-target),lambda x:a,
                                 [0.,0.],[-1.,-1.],[1.,1.],100)
        np.testing.assert_allclose(result.x,[1.,-1.],atol=1e-8)
        np.testing.assert_array_equal(result.active_mask,[1,-1])
        self.assertLess(result.optimality,1e-8)

    def test_coupled_solution_and_domain_rejection(self):
        class Unsupported(ValueError):pass
        rejected=[]
        a=np.array([[100.,99.],[0.,.1]])
        target=np.array([.3,-.1])
        def residual(x):
            if x[0]>.6:raise Unsupported('finite physical domain')
            return a@(x-target)
        result=minimize_residual(residual,lambda x:a,[0.,0.],[-1.,-1.],[1.,1.],
            200,domain_exceptions=(Unsupported,),on_reject=lambda x,e:rejected.append(x))
        np.testing.assert_allclose(result.x,target,atol=2e-5)
        self.assertLess(result.cost,1e-10)

    def test_unexpected_errors_propagate(self):
        def residual(x):raise RuntimeError('broken model')
        with self.assertRaisesRegex(RuntimeError,'broken model'):
            minimize_residual(residual,lambda x:np.ones((1,1)),[0.],[-1.],[1.])


class WhitenedOptimizerTests(unittest.TestCase):
    def test_coupled_rotated_metric_and_bounds(self):
        from scripts.battery_models.scaled_optimizer import minimize_whitened_residual
        a=np.array([[100.,99.],[0.,.1]])
        target=np.array([.3,-.1])
        result=minimize_whitened_residual(lambda x:a@(x-target),lambda x:a,
            [0.,0.],[-1.,-1.],[1.,1.],50)
        np.testing.assert_allclose(result.x,target,atol=2e-6)
        self.assertLess(result.cost,1e-12)
        result=minimize_whitened_residual(lambda x:x-[3.,-2.],lambda x:np.eye(2),
            [0.,0.],[-1.,-1.],[1.,1.],50)
        np.testing.assert_allclose(result.x,[1.,-1.],atol=1e-7)

    def test_nonlinear_actual_objective(self):
        from scripts.battery_models.scaled_optimizer import minimize_whitened_residual
        def residual(x):return np.array([10*(x[1]-x[0]**2),1-x[0]])
        def derivative(x):return np.array([[-20*x[0],10.],[-1.,0.]])
        result=minimize_whitened_residual(residual,derivative,[-1.,1.],[-2.,-2.],[2.,2.],100)
        np.testing.assert_allclose(result.x,[1.,1.],atol=3e-5)
        self.assertLess(result.cost,1e-9)

    def test_failed_trial_backtracks_without_evaluating_its_gradient(self):
        from scripts.battery_models.scaled_optimizer import minimize_whitened_residual
        class Unresolved(ValueError):pass
        rejected=[]
        def residual(x):
            if x[0]>.6:raise Unresolved('unresolved integration')
            return np.array([np.exp(5*x[0])-np.exp(1.5)])
        def derivative(x):
            self.assertLessEqual(x[0],.6)
            return np.array([[5*np.exp(5*x[0])]])
        result=minimize_whitened_residual(residual,derivative,[0.],[-1.],[1.],100,
            domain_exceptions=(Unresolved,),on_reject=lambda x,e:rejected.append(x.copy()))
        self.assertGreater(len(rejected),0)
        np.testing.assert_allclose(result.x,[.3],atol=1e-6)


class BoundedDescentTests(unittest.TestCase):
    def test_coupled_problem_and_active_bound(self):
        from scripts.battery_models.scaled_optimizer import minimize_bounded_residual
        a=np.array([[100.,99.],[0.,.1]]);target=np.array([.3,-.1])
        def residual(x):
            self.assertTrue(np.all(x>=-1));self.assertTrue(np.all(x<=1))
            return a@(x-target)
        result=minimize_bounded_residual(residual,lambda x:a,[0.,0.],[-1.,-1.],[1.,1.],100)
        np.testing.assert_allclose(result.x,target,atol=3e-5)
        result=minimize_bounded_residual(lambda x:x-[3.,-2.],lambda x:np.eye(2),[0.,0.],[-1.,-1.],[1.,1.],50)
        np.testing.assert_allclose(result.x,[1.,-1.],atol=1e-7)
        self.assertLess(result.optimality,1e-6)
    def test_nonlinear_descent_preserves_true_loss(self):
        from scripts.battery_models.scaled_optimizer import minimize_bounded_residual
        def residual(x):return np.array([10*(x[1]-x[0]**2),1-x[0]])
        def derivative(x):return np.array([[-20*x[0],10.],[-1.,0.]])
        result=minimize_bounded_residual(residual,derivative,[-1.,1.],[-2.,-2.],[2.,2.],100)
        np.testing.assert_allclose(result.x,[1.,1.],atol=3e-5)
        self.assertTrue(np.all(np.diff([s['cost'] for s in result.step_history])<=0))
    def test_unresolved_proposals_backtrack(self):
        from scripts.battery_models.scaled_optimizer import minimize_bounded_residual
        class Unresolved(ValueError):pass
        rejected=[]
        def residual(x):
            if x[0]>.6:raise Unresolved('unresolved integration')
            return np.array([np.exp(5*x[0])-np.exp(1.5)])
        def derivative(x):return np.array([[5*np.exp(5*x[0])]])
        result=minimize_bounded_residual(residual,derivative,[0.],[-1.],[1.],50,
            domain_exceptions=(Unresolved,),on_reject=lambda x,e:rejected.append(x.copy()))
        self.assertGreater(len(rejected),0)
        np.testing.assert_allclose(result.x,[.3],atol=1e-6)


class SecantBoundedDescentTests(unittest.TestCase):
    def test_stiff_shared_constraint_does_not_hide_weak_shape_direction(self):
        from scripts.battery_models.scaled_optimizer import minimize_bounded_residual
        # One very sensitive experiment fixes the sum, while other experiments
        # identify how that sum is split. Column normalization plus damping can
        # suppress the latter direction even with an exact Jacobian.
        matrix=np.array([[1e6,1e6],[1.,0.],[0.,1.]])
        target=np.array([.3,1.7])
        residual=lambda x:matrix@(x-target)
        old=minimize_bounded_residual(residual,lambda x:matrix,[1.,1.],[0.,0.],[2.,2.],4)
        result=minimize_bounded_residual(residual,lambda x:matrix,[1.,1.],[0.,0.],[2.,2.],4,
                                        parameter_metric='bounds',refresh_interval=4)
        np.testing.assert_allclose(result.x,target,atol=1e-6)
        self.assertLess(result.cost,old.cost*1e-8)
        self.assertTrue(np.all(np.diff([s['cost'] for s in result.step_history])<0))

    def test_secants_reduce_full_derivatives_and_preserve_actual_descent(self):
        from scripts.battery_models.scaled_optimizer import minimize_bounded_residual
        def residual(x):return np.array([10*(x[1]-x[0]**2),1-x[0]])
        def derivative(x):return np.array([[-20*x[0],10.],[-1.,0.]])
        result=minimize_bounded_residual(residual,derivative,[-1.,1.],[-2.,-2.],[2.,2.],100,refresh_interval=4)
        np.testing.assert_allclose(result.x,[1.,1.],atol=3e-5)
        self.assertTrue(np.all(np.diff([s['cost'] for s in result.step_history])<0))
        self.assertLess(result.njev,len(result.step_history))
        self.assertTrue(any(s['jacobian_age']>0 for s in result.step_history))
        self.assertLess(result.optimality,1e-6)

    def test_bound_and_six_orders_of_parameter_scaling(self):
        from scripts.battery_models.scaled_optimizer import minimize_bounded_residual
        a=np.diag([.001,1000.]);target=np.array([3.,-2.])
        result=minimize_bounded_residual(lambda x:a@(x-target),lambda x:a,[0.,0.],[-1.,-1.],[1.,1.],50,refresh_interval=4)
        np.testing.assert_allclose(result.x,[1.,-1.],atol=1e-7)
        self.assertLess(result.optimality,1e-6)
