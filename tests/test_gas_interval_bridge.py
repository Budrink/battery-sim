"""Independent cycle-current checks; not full nonlinear Sik qualification."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.stats import poisson
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from gas_interval_bridge import exponential_bridge, collocation_bridge, sample_bridge, validate_bridge
from probe_gas_large_step import radau_tableau, collocation
from probe_gas_interval_cycles import fixtures


def ring(forward, backward=0.):
    edges = [(0,1),(1,2),(2,3),(3,0)]
    q = np.zeros((4,4))
    for a,b in edges:
        q[b,a] += forward; q[a,a] -= forward
        q[a,b] += backward; q[b,b] -= backward
    return q, edges


class BridgeTests(unittest.TestCase):
    def test_directed_ring_against_poisson_jump_count(self):
        for mean in (.005,.2,1.,10.,100.,200.):
            q,edges = ring(mean)
            bridge = exponential_bridge(q,edges,1.)
            limit = int(poisson.ppf(1-1e-15,mean))+8
            probabilities = poisson.pmf(np.arange(limit+1),mean)
            p = np.zeros((4,4)); counts = np.zeros((4,4,4))
            for source in range(4):
                for jumps,weight in enumerate(probabilities):
                    dest=(source+jumps)%4; p[dest,source]+=weight
                    for e,(a,_) in enumerate(edges):
                        crossings=(jumps+3-(a-source)%4)//4
                        counts[e,dest,source]+=weight*crossings
            np.testing.assert_allclose(bridge['probability'],p,rtol=1e-11,atol=1e-14)
            np.testing.assert_allclose(bridge['positive'],counts,rtol=1e-11,atol=1e-14)
            np.testing.assert_array_equal(bridge['negative'],np.zeros_like(counts))

    def test_stationary_endpoint_does_not_erase_circulation(self):
        q,edges = ring(100.,20.)
        bridge = exponential_bridge(q,edges,.2)
        np.testing.assert_allclose(bridge['probability']@np.ones(4),1.,atol=1e-13)
        np.testing.assert_allclose(bridge['signed'].sum(axis=(1,2)),16.,atol=1e-12)
        rng = np.random.default_rng(712)
        for _ in range(20):
            before=np.array([1.,2.,3.,4.])
            after,face=sample_bridge(before,bridge,128,rng.random(4))
            divergence=np.zeros(4)
            for e,(a,b) in enumerate(edges):divergence[a]-=face[e];divergence[b]+=face[e]
            np.testing.assert_allclose(divergence,after-before,atol=1e-12)

    def test_closed_faces_and_disconnected_components(self):
        q=np.zeros((4,4)); q[:2,:2]=[[-2,1],[2,-1]];q[2:,2:]=[[-3,4],[3,-4]]
        edges=[(0,1),(1,2),(2,3),(3,0)]
        bridge=exponential_bridge(q,edges,.2)
        np.testing.assert_array_equal(bridge['positive'][[1,3]],0.)
        np.testing.assert_array_equal(bridge['negative'][[1,3]],0.)
        after,face=sample_bridge([1.,0.,0.,0.],bridge,128,[.2,.3,.4,.5])
        np.testing.assert_array_equal(after[2:],0.)
        np.testing.assert_array_equal(face[[1,3]],0.)

    def test_collocation_bridge_uses_same_endpoint_and_current_law(self):
        q,edges=ring(2.,.5)
        c,a=radau_tableau(7); a=a*(2*c)[None,:]
        exact=exponential_bridge(q,edges,.2)
        actual=collocation_bridge([q]*7,a,edges,.2)
        np.testing.assert_allclose(actual['probability'],exact['probability'],atol=1e-7)
        np.testing.assert_allclose(actual['positive'],exact['positive'],atol=1e-7)
        np.testing.assert_allclose(actual['negative'],exact['negative'],atol=1e-7)

    def test_reject_negative_path_weight_even_with_positive_endpoints(self):
        q,edges=ring(2.,.5)
        bridge=exponential_bridge(q,edges,.2)
        positive=bridge['positive'].copy();positive[0,0,0]=-1e-16
        with self.assertRaisesRegex(ValueError,'Negative'):
            validate_bridge(bridge['probability'],positive,bridge['negative'],edges)

    def test_equal_pressure_multicycle_refinement_does_not_relax_residual(self):
        f=fixtures()[3]
        for scale,dt in ((1.,.005),(100.,.1)):
            f.k=fixtures()[3].k*scale
            d={}
            result=collocation(f,f.initial,dt,7,d,time_power=2,bridge_diagnostics=True)
            self.assertLess(d['residual'],1e-8)
            for field,name in enumerate(('mass','energy')):
                bridge=d[name+'_bridge']
                np.testing.assert_allclose(np.asarray(bridge['probability'])@f.initial[field*4:field*4+4],
                                           result[field*4:field*4+4],rtol=1e-8,atol=1e-10)
                np.testing.assert_allclose(np.asarray(bridge['signed']).sum(axis=1),
                                           d[name+'_face_operator'],atol=1e-9)


if __name__=='__main__':unittest.main()
