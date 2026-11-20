from pathlib import Path
import unittest
import numpy as np

from scripts.battery_models.a123_aging import extract
from scripts.battery_models.a123_capacity import response


class WholeCellBoundary(unittest.TestCase):
    def test_input_stress_response_is_positive_and_monotone(self):
        p=[np.log(.002),2.2,2.]
        q=np.linspace(0.,20000.,100)
        low=response(p,q,6.2);high=response(p,q,10.4)
        self.assertEqual(low[0],1.)
        self.assertTrue(np.all(low>0))
        self.assertTrue(np.all(np.diff(low)<=0))
        self.assertTrue(np.all(high<=low))
        with self.assertRaises(ValueError):response(p,[-1.],6.2)
        with self.assertRaises(ValueError):response(p,[0.],float('nan'))

    def test_final_history_refused_before_workbook_open(self):
        policy={'fit':['95k km case','300k km case'],'development_check':[],
                'final_validation':['206k km case']}
        with self.assertRaisesRegex(ValueError,'sealed'):
            extract(Path('/missing/workbook.xlsx'),policy,['206k km case'])
        with self.assertRaisesRegex(ValueError,'sealed'):
            extract(Path('/missing/workbook.xlsx'),policy,['95k km case','206k km case'])


if __name__=='__main__':unittest.main()
