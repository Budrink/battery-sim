import tempfile
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from battery_models.mapped_inputs import MappedInputs


class MappedInputTests(unittest.TestCase):
    def test_exact_nested_and_sparse_values(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MappedInputs(directory, threshold_bytes=1)
            array = np.arange(30, dtype=np.float64).reshape(5, 6)[:, ::2]
            sparse = csr_matrix(array)
            expected = sparse @ np.arange(3.)
            data = {'nested': [array, (np.array([1, 2], dtype=np.int32),)], 'sparse': sparse}
            store.map(data)
            np.testing.assert_array_equal(data['nested'][0], array)
            np.testing.assert_array_equal(data['sparse'] @ np.arange(3.), expected)
            self.assertEqual(data['nested'][1][0].dtype, np.int32)
            self.assertFalse(data['nested'][0].flags.writeable)
            count = store.arrays
            store.map(data)
            self.assertEqual(store.arrays, count)
            store.directory.cleanup()


if __name__ == '__main__':
    unittest.main()
