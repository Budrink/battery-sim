"""Sparse interval research tests, not production MC qualification."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from gas_sparse_interval import GasGraph,positive_solve,divergence,sparse_radau_interval,IntervalJacobian
from probe_gas_large_step import Fixture,collocation,radau_tableau


def graph(f):
    return GasGraph(f.v,f.cs,np.array(f.edges),np.full(len(f.edges),f.k))


class SparseIntervalTests(unittest.TestCase):
    def test_exact_equilibrium_with_unequal_volumes_and_heat_capacity(self):
        volumes=np.array([.5,1.,2.,4.]);capacity=np.array([0.,10.,20.,30.])
        g=GasGraph(volumes,capacity,np.array([(0,1),(1,2),(2,3),(3,0),(1,3)]),np.full(5,100.))
        mass=2.*volumes;initial=np.r_[mass,mass+capacity]
        actual,d=sparse_radau_interval(g,initial,.2)
        np.testing.assert_allclose(actual,initial,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(d['face_integrals'],0.,atol=1e-12)

    def test_equilibration_matches_explicit_matrix_norms(self):
        from probe_interval_gpu_linear import equilibrate
        f=Fixture('equilibration',[870,400,300,500],[4,1,2,3],capacity=30.)
        f.edges.extend([(3,0),(0,2),(1,3)])
        g=graph(f);c,a=radau_tableau(7);a=a*(2*c)[None,:]
        z=np.r_[np.log(f.initial),[1.,-2.,3.,-4.,5.,6.]]
        op=IntervalJacobian(g,np.tile(z,(7,1)),a,.2,f.initial.copy(),16.)
        left,right=equilibrate(op);m=op.assemble().toarray()
        np.testing.assert_allclose(left.ravel(),1/np.linalg.norm(m,axis=1),rtol=1e-12)
        np.testing.assert_allclose(right.ravel(),1/np.linalg.norm(left.ravel()[:,None]*m,axis=0),rtol=1e-12)

    def test_matrix_free_and_adjoint_match_assembled_operator(self):
        f=Fixture('matrix-free',[870,400,300,500],[4,1,2,3],capacity=30.)
        f.edges.extend([(3,0),(0,2),(1,3)]);g=graph(f)
        c,a=radau_tableau(7);a=a*(2*c)[None,:]
        z=np.r_[np.log(f.initial),[1.,-2.,3.,-4.,5.,6.]]
        states=np.array([z*(1.+.01*i) for i in range(7)])
        scale=np.repeat(f.initial.reshape(2,4).sum(axis=1)/4,4)
        op=IntervalJacobian(g,states,a,.2,scale,16.)
        matrix=op.assemble();rng=np.random.default_rng(123)
        v,w=rng.normal(size=(2,len(z)*7))
        np.testing.assert_allclose(op.matvec(v),matrix@v,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(op.rmatvec(w),matrix.T@w,rtol=1e-12,atol=1e-12)
        self.assertAlmostEqual(float(w@op.matvec(v)),float(op.rmatvec(w)@v),places=10)

    def test_flux_matches_independent_original_law(self):
        for cs in (0.,100.):
            f=Fixture('check',[870,400,300,500],[4,1,2,3],capacity=cs,volumes=[.5,1,2,4])
            f.edges=[(0,1),(1,2),(2,3),(3,0),(0,2),(1,3)]
            g=graph(f);m,e=f.generator(f.initial);flux=g.fluxes(f.initial)
            for field,q in enumerate((m,e)):
                target=q@f.initial[field*4:(field+1)*4]
                np.testing.assert_allclose(divergence(g.edges,flux[field,:,0]-flux[field,:,1],4),target,rtol=2e-13,atol=1e-10)

    def test_edge_jacobian_against_finite_difference_and_original(self):
        f=Fixture('jac',[870,400,300,500],[4,1,2,3],capacity=30.,volumes=[.5,1,2,4])
        f.edges=[(0,1),(1,2),(2,3),(3,0),(0,2),(1,3)];g=graph(f)
        z=np.r_[np.log(f.initial),[1.,-2.,3.,-4.,5.,6.]]
        jr,jc=g.stage(z,True);ref_r,ref_c=f.stage_jacobian(z)
        np.testing.assert_allclose(jr.toarray(),ref_r,rtol=2e-13,atol=1e-10)
        np.testing.assert_allclose(jc.toarray(),ref_c,rtol=2e-13,atol=1e-10)
        for col in range(len(z)):
            d=np.zeros(len(z));d[col]=1e-5
            a=g.stage(z+d);b=g.stage(z-d)
            np.testing.assert_allclose(jr[:,col].toarray().ravel(),(a[0]-b[0])/2e-5,rtol=2e-7,atol=1e-5)
            np.testing.assert_allclose(jc[:,col].toarray().ravel(),(a[1]-b[1])/2e-5,rtol=2e-7,atol=1e-6)

    def test_resolvent_analytic_two_volumes(self):
        y=np.array([4.,1.]);edges=np.array([[0,1]])
        for activity in (.001,1.,1e4):
            x,face,nnz,res=positive_solve(y,y,activity*y[None,:],edges)
            expected=2.5+np.array([1.,-1.])*1.5/(1.+2.*activity)
            np.testing.assert_allclose(x,expected,rtol=1e-11)
            np.testing.assert_allclose(x-y,divergence(edges,face,2),atol=1e-11)
            self.assertEqual(nnz,4)

    def test_large_sparse_resolvent_no_dense_probability_matrix(self):
        n=4096;edges=np.array([(i,i+1) for i in range(n-1)])
        y=np.linspace(1.,2.,n);integrated=np.stack((y[:-1],y[1:]),axis=-1)*10.
        x,face,nnz,res=positive_solve(y,y,integrated,edges)
        self.assertLessEqual(nnz,3*n)
        self.assertLess(abs(x.sum()-y.sum())/y.sum(),1e-12)
        self.assertTrue(np.all(x>0))

    def test_sparse_radau_matches_independent_dense_interval(self):
        for cyclic in (False,True):
            f=Fixture('radau',[870,400,300,500],[4,1,2,3],capacity=10.)
            if cyclic:f.edges.append((3,0))
            ref=collocation(f,f.initial,.025,7,time_power=2)
            actual,d=sparse_radau_interval(graph(f),f.initial,.025)
            np.testing.assert_allclose(actual,ref,rtol=1e-7,atol=1e-9)
            self.assertLess(d['balance'],1e-12)
            self.assertLess(d['collocation_residual'],1e-8)

    def test_edge_orientation_does_not_change_trajectory(self):
        f=Fixture('orientation',[870,400,300,500],[4,1,2,3],capacity=10.)
        f.edges.append((3,0));g=graph(f)
        a,da=sparse_radau_interval(g,f.initial,.025)
        g.edges=g.edges[:,::-1]
        b,db=sparse_radau_interval(g,f.initial,.025)
        np.testing.assert_allclose(a,b,rtol=1e-8)
        np.testing.assert_allclose(da['face_integrals'],-np.array(db['face_integrals']),rtol=1e-7,atol=1e-9)


if __name__=='__main__':unittest.main()
