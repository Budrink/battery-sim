"""Analytic response constraints independent of the HG2 observations."""
import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scripts.hg2.analytic_aging import features, predict, response, fit
from scripts.hg2.analytic_surface import predict as surface_predict

CFG=dict(age_temp='25',I_chg_max_cyc_A='1',I_dischg_max_cyc_A='-1',V_min_cyc_V='2.5',V_max_cyc_V='4.2')


class AnalyticAging(unittest.TestCase):
    def test_origin_monotonicity_and_small_first_charge(self):
        rng=np.random.default_rng(207)
        for mode in (False,True,'extended'):
            n=len(features(CFG,mode));power_dim=6 if mode=='extended' else 3
            for family in ('log_power','saturation_power'):
                for _ in range(12):
                    p=rng.uniform(-3,3,2*n+power_dim+1);p[n]+=6;p[-1]=rng.uniform(np.log(5),np.log(1500))
                    model=dict(parameters=p.tolist(),family=family,interactions=mode)
                    q=np.r_[0.,1.,np.geomspace(1.01,100000,200)]
                    c=dict(configuration=CFG,nominal_charges=q)
                    r=predict(model,c)
                    self.assertEqual(r[0],1.)
                    self.assertLessEqual(1-r[1],.001)
                    self.assertTrue(np.all((r>=0)&(r<=1)))
                    self.assertTrue(np.all(np.diff(r)<=0))
                    np.testing.assert_array_equal(r,predict(model,dict(c,id='any',capacity=np.zeros(len(q)))))

    def test_complex_step_jacobian_matches_finite_difference(self):
        f=features(dict(CFG,age_temp='40',I_chg_max_cyc_A='3'),'extended')
        n=len(f);p=np.zeros(2*n+7);p[n]=np.log(900);p[-1]=np.log(150)
        q=np.array([10.,100.,1000.])
        for family in ('log_power','saturation_power'):
            fun=lambda x: response(x,f,q,family)
            np.testing.assert_allclose(approx_derivative(fun,p,method='cs'),
                                       approx_derivative(fun,p,method='3-point'),atol=1e-8,rtol=1e-5)

    def test_recovers_synthetic_curve_without_spatial_or_cell_parameters(self):
        q=np.linspace(0,1600,50);p=np.zeros(16);p[0]=.5;p[6]=np.log(1400);p[12]=-1.;p[-1]=np.log(200)
        truth=dict(parameters=p.tolist(),family='log_power',interactions=False)
        c=dict(id='synthetic',configuration=CFG,nominal_charges=q,days=q/5,initial_capacity=3.,split='fit')
        c['capacity']=3*predict(truth,c)
        candidate=fit([c],'log_power',False,.001)
        np.testing.assert_allclose(predict(candidate,c),c['capacity']/3,atol=1e-5)

    def test_gaussian_coefficient_surface_keeps_inventory_constraints(self):
        centers=np.array([[0,0,0,0,1],[1,1,1,1,0]],dtype=float)
        parameters=[.5,-1.,np.log(900),np.log(1800),-1.,2.,np.log(200)]
        model=dict(centers=centers.tolist(),parameters=parameters,width=.35)
        q=np.r_[0.,1.,np.linspace(10,10000,200)]
        c=dict(configuration=CFG,nominal_charges=q)
        r=surface_predict(model,c)
        self.assertEqual(r[0],1.)
        self.assertLessEqual(1-r[1],.001)
        self.assertTrue(np.all(np.diff(r)<=0))

if __name__=='__main__':unittest.main()
