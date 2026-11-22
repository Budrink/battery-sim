import unittest
import numpy as np
from scripts.battery_models.hg2_capacity_mixture import retention


class MixtureTests(unittest.TestCase):
    def test_unseen_input_uses_retained_prior(self):
        np.testing.assert_array_equal(retention([1.,.8],[1.,.6],'2',{'2':.5},known_regime=False),[1.,.8])

    def test_bounded_convex_mixture(self):
        x=retention([1.,.8],[1.,.6],'2',{'2':.5})
        np.testing.assert_allclose(x,[1.,.7])
        with self.assertRaises(ValueError):retention([1.],[1.],'2',{'2':1.1})

    def test_bad_inputs_rejected(self):
        with self.assertRaises(ValueError):retention([1.,.8],[1.],'2',{'2':.5})
        with self.assertRaises(ValueError):retention([np.nan],[1.],'2',{'2':.5})


if __name__=='__main__':unittest.main()
