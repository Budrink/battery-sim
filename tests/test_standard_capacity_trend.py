import unittest
from unittest.mock import patch
import numpy as np
from scripts.battery_models.standard_capacity_trend import curve, sample_state


class StandardCapacityTrendTests(unittest.TestCase):
    def test_samples_integrated_states_not_measured_capacity(self):
        case=dict(cell='fixture',edges=np.linspace(0,10,101),
                  observations={'capacity_ah':[1000.,-1000.]})
        state={'persistent':.01*case['edges'],'labile':np.zeros(101)}
        positions,selected=sample_state(case,state,0,10,count=11)
        np.testing.assert_array_equal(selected['persistent'],state['persistent'][positions])
        selected['persistent'][0]=9.
        self.assertEqual(state['persistent'][0],0.)

    def test_one_fixed_protocol_and_unaltered_states(self):
        class Observer:
            circuit=object()
            electrical={}
            def coordinates(self,p,c,s,pos,endpoint_state):
                assert endpoint_state
                return np.c_[3.*(1-s['persistent']),np.zeros(len(pos)),np.zeros(len(pos))]
        case={'cell':'fixture','edges':np.arange(3.)}
        state={'persistent':np.array([0.,.1,.2])}
        boundaries=[]
        def discharge(circuit,row,x,electrical):
            boundaries.append((row['initial_v'],row['full_current'].copy(),row['full_temperature'].copy()))
            return dict(valid_domain=True,capacity_ah=float(x[0]))
        with patch('scripts.battery_models.standard_capacity_trend.discharge',side_effect=discharge):
            result=curve(Observer(),None,case,np.arange(3),state)
        np.testing.assert_allclose(result['trend_capacity_ah'],[3.,2.7,2.4])
        for v,current,temp in boundaries:
            self.assertEqual(v,4.2)
            np.testing.assert_array_equal(current,[-3.35,-3.35])
            np.testing.assert_array_equal(temp,[25.,25.])
        self.assertTrue(result['conditional_markers'])
