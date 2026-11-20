"""Inventory constraints and recovery checks for the empirical HG2 surrogate."""
import unittest
import numpy as np
from scripts.hg2.empirical_aging import KNOTS, basis, fit, predict, stress, weights

CFG=dict(age_temp='25',I_chg_max_cyc_A='1',I_dischg_max_cyc_A='-1',V_min_cyc_V='2.5',V_max_cyc_V='4.2')


class EmpiricalAging(unittest.TestCase):
    def test_bounded_monotone_fresh_and_extrapolated_inventory(self):
        rng=np.random.default_rng(9)
        centers=np.array([stress(CFG),stress(dict(CFG,age_temp='40'))])
        coeff=rng.uniform(0.,.3,(2,len(KNOTS)-1))
        coeff[:,0]=-np.log(.999)*10
        model=dict(centers=centers.tolist(),coefficients=coeff.ravel().tolist(),width=.35,knots=KNOTS.tolist())
        q=np.r_[0.,1.,np.linspace(10,20000,1000)]
        for t in ('0','25','32','40','90'):
            c=dict(configuration=dict(CFG,age_temp=t),nominal_charges=q)
            r=predict(model,c)
            self.assertEqual(r[0],1.)
            self.assertLessEqual(1-r[1],.001+1e-12)
            self.assertTrue(np.all((r>=0)&(r<=1)))
            self.assertTrue(np.all(np.diff(r)<=1e-14))

    def test_linear_hazard_recovery_without_cell_id(self):
        q=np.linspace(0,1000,41)
        c=dict(id='synthetic',configuration=CFG,nominal_charges=q,days=q/5,
               capacity=3*np.exp(-.0003*q),initial_capacity=3.,split='fit')
        model=fit([c],.35,.03)
        np.testing.assert_allclose(predict(model,c),c['capacity']/3,atol=2e-7)
        changed=dict(c,id='unknown',capacity=np.zeros(len(q)))
        np.testing.assert_array_equal(predict(model,c),predict(model,changed))

    def test_nonnegative_partition_and_continuous_end(self):
        w=weights(np.full(5,1000.),np.array([np.zeros(5),np.ones(5)]),.001)
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertAlmostEqual(float(w.sum()),1.)
        a=basis(np.array([KNOTS[-1]-1e-8,KNOTS[-1],KNOTS[-1]+1e-8]))
        self.assertLess(float(np.max(np.diff(a,axis=0))),1e-9)
        with self.assertRaises(ValueError):basis(np.array([-1.]))

if __name__=='__main__':unittest.main()
