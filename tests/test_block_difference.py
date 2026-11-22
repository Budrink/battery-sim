import unittest

import numpy as np

from battery_models.block_difference import evaluate
from battery_models.bounded_difference import jacobian


class BlockDifferenceTests(unittest.TestCase):
    def test_identical_interior_and_bound_probes(self):
        blocks = [lambda x: np.array([x[0]**3 + x[1], np.exp(x[1])]),
                  lambda x: np.array([np.sin(x[0]*x[1])]),
                  lambda x: np.array([x[1]**2 - x[0]])]
        full = lambda x: np.concatenate([f(x) for f in blocks])
        for point in ([.3, .7], [0., 1.], [1., 0.]):
            expected = jacobian(full, [0., 0.], [1., 1.], 1e-5, central=True)(point)
            actual = evaluate(blocks, point, [0., 0.], [1., 1.])
            np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
