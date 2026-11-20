import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from battery_models.multi_rc import monotonic_fit


class MonotonicFitTest(unittest.TestCase):
    def test_projection_known_solution(self):
        # The exact isotonic least-squares solution pools 3,1 to 2,2.
        actual=monotonic_fit(np.eye(3),np.array([3.,1.,4.]),
            np.zeros(3),np.full(3,5.),np.zeros(3),np.ones(3))
        np.testing.assert_allclose(actual,[2.,2.,4.],atol=1e-6)

    def test_base_is_part_of_constraint(self):
        base=np.array([3.,3.2,3.4]);target=np.array([.1,0.,-.1,.02])
        actual=monotonic_fit(np.eye(4),target,np.full(4,-1.),np.ones(4),base,np.zeros(4))
        np.testing.assert_allclose(actual,target,atol=1e-6)


if __name__=='__main__':unittest.main()
