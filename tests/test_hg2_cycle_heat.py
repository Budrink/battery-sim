import unittest

import numpy as np

from scripts.hg2.thermal_source import hats, sources
from scripts.hg2.thermal_fixture import fixture
from scripts.hg2.conditioned_core import contents_network


class CycleHeatTests(unittest.TestCase):
    def test_partition_and_endpoint_policy(self):
        soc=np.array([-2.,0.,3.,10.,24.,50.,99.,100.,102.])
        basis=hats(soc)
        np.testing.assert_allclose(basis.sum(axis=1),1.)
        self.assertTrue(np.all(basis>=0.))
        np.testing.assert_array_equal(basis[0],basis[1])
        np.testing.assert_array_equal(basis[-1],basis[-2])

    def test_joule_even_entropy_odd_and_zero_current(self):
        c=dict(soc_percent=np.array([5.,40.,80.]),current_a=np.array([3.,1.,0.]),
               bath_k=np.array([298.15,313.15,298.15]))
        plus=sources(c,core_k=np.array([300.,315.,300.]))
        minus=sources(dict(c,current_a=-c['current_a']),core_k=np.array([300.,315.,300.]))
        np.testing.assert_array_equal(plus[:,:6],minus[:,:6])
        np.testing.assert_array_equal(plus[:,6:],-minus[:,6:])
        np.testing.assert_array_equal(plus[-1],0.)

    def test_contact_adjustment_does_not_change_bulk_or_capacity(self):
        original=fixture();adjusted=fixture(contact_scale=2.)
        self.assertEqual(original['cells'],adjusted['cells'])
        a,b=original['shells'][0],adjusted['shells'][0]
        for key in ('thickness_m','specific_heat_j_kg_k','density_kg_m3','conductivity_w_per_m_k'):
            self.assertEqual(a[key],b[key])
        self.assertEqual(b['contents_connectivity_per_m2']['active_conductance_w_per_k'],
                         2*a['contents_connectivity_per_m2']['active_conductance_w_per_k'])

    def test_observed_shell_finite_core_lag_and_energy(self):
        mesh=dict(objects=[dict(id='HG2'),dict(id='shell')],
                  volumes=[dict(object=0,capacity_j_per_k=35.),dict(object=1,capacity_j_per_k=3.)],
                  links=[dict(a=0,b=1,g_w_per_k=.5,series_resistance_k_per_w=0.)],
                  max_final_relative_conductance_change=0.)
        network,steel=contents_network(mesh,1.)
        self.assertEqual(steel,3.)
        t=np.arange(101.)
        p,ledger=network.replay_power(t,np.zeros(len(t)),np.full(len(t),310.),300.,
                                      projected=True,with_ledger=True)
        np.testing.assert_allclose(p['core_k'],310.-10.*np.exp(-t/70.),atol=1e-10)
        self.assertLess(p['core_k'][-1],310.)
        np.testing.assert_allclose(ledger['residual_j'],0.,atol=1e-9)


if __name__=='__main__':
    unittest.main()
