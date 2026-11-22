import unittest
import numpy as np
from battery_models.mixed_radix import encode


class MixedRadixTests(unittest.TestCase):
    def test_high_resolution_pulse_grid_roundtrip_above_signed_limit(self):
        radices = [639410, 1920, 16000, 1600, 480]
        coordinates = [np.array([0, r-1, r//2], dtype=np.int64) for r in radices]
        packed = encode(coordinates, radices)
        self.assertGreater(int(packed[1]), np.iinfo(np.int64).max)
        for coordinate, radix in reversed(list(zip(coordinates, radices))):
            np.testing.assert_array_equal(packed % np.uint64(radix), coordinate)
            packed //= np.uint64(radix)
        np.testing.assert_array_equal(packed, 0)

    def test_legacy_safe_keys_are_identical(self):
        coordinates = [np.array([1, 5, 2]), np.array([3, 7, 8]), np.array([4, 0, 1])]
        np.testing.assert_array_equal(encode(coordinates, [10, 12, 6]),
                                      (coordinates[0]*12+coordinates[1])*6+coordinates[2])

    def test_overflow_and_invalid_coordinates_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'capacity'):
            encode([np.array([0]), np.array([0])], [2**32, 2**33])
        for value in (-1, 5):
            with self.assertRaises(ValueError):
                encode([np.array([value])], [5])


if __name__ == '__main__':
    unittest.main()
