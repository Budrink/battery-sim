import unittest
import numpy as np

from scripts.battery_models.fork_difference import evaluate


class ForkDifferenceTests(unittest.TestCase):
    def test_inherited_callback_matches_serial_interior_and_boundaries(self):
        cache={};offset=np.array([.4,.7])
        def function(x):
            key=tuple(x)
            if key not in cache:cache[key]=np.array([np.exp(x[0])+x[1]**3,x[0]*x[1]])+offset
            return cache[key].copy()
        for x in ([.6,1.1],[0.,2.]):
            serial=evaluate(function,x,[0,0],[2,2])
            before=len(cache)
            parallel=evaluate(function,x,[0,0],[2,2],workers=2)
            np.testing.assert_array_equal(serial,parallel)
            self.assertEqual(len(cache),before)

    def test_unqualified_worker_count_is_refused(self):
        with self.assertRaises(ValueError):evaluate(lambda x:x,[1.],[0.],[2.],workers=4)
