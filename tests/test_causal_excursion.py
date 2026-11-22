import unittest
import numpy as np
from scripts.battery_models.causal_excursion import completed_charge


class CausalExcursionTests(unittest.TestCase):
    def test_discharge_pulses_keep_past_charge_and_new_charge_resets(self):
        q=np.array([.1,.3,.3,.3,.3,.3,.4,.6,.6])
        current=[1,1,0,-2,0,-2,1,1,-2]
        depth,_=completed_charge(q,current)
        np.testing.assert_allclose(depth,[.05,.2,.3,.3,.3,.3,.05,.2,.3])

    def test_file_partition_and_prefix_causality(self):
        q=np.array([.1,.3,.3,.3,.3,.3,.4,.6,.6]);i=np.array([1,1,0,-2,0,-2,1,1,-2])
        whole,end=completed_charge(q,i)
        for k in range(1,len(q)):
            left,carry=completed_charge(q[:k],i[:k]);right,state=completed_charge(q[k:]-q[k-1],i[k:],carry)
            np.testing.assert_allclose(np.r_[left,right],whole,atol=1e-15)
            np.testing.assert_allclose(state,end,atol=1e-15)
            np.testing.assert_array_equal(left,whole[:k])

    def test_unknown_initial_discharge_has_no_invented_depth(self):
        d,_=completed_charge([0,0,.1,.1],[-2,0,1,-2])
        np.testing.assert_allclose(d,[0,0,.05,.1])
        with self.assertRaises(ValueError):completed_charge([.2,.1],[1,1])
