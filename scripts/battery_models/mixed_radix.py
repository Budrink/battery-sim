"""Exact nonnegative joint-bin keys, with an explicit capacity check."""
import math
import numpy as np


def encode(columns, radices):
    if not columns or len(columns) != len(radices):
        raise ValueError('One radix per coordinate is required')
    if any(not isinstance(r, (int, np.integer)) or r <= 0 for r in radices):
        raise ValueError('Positive integer radices are required')
    if math.prod(int(r) for r in radices) - 1 > np.iinfo(np.uint64).max:
        raise ValueError('Joint grid exceeds uint64 key capacity; no wrapping allowed')
    shape = np.asarray(columns[0]).shape
    result = np.zeros(shape, dtype=np.uint64)
    for values, radix in zip(columns, radices):
        values = np.asarray(values)
        if values.shape != shape or not np.issubdtype(values.dtype, np.integer):
            raise ValueError('Joint-bin coordinates must be same-shaped integer arrays')
        if np.any(values < 0) or np.any(values >= radix):
            raise ValueError('Joint-bin coordinate outside radix; no clipping allowed')
        result = result * np.uint64(radix) + values.astype(np.uint64)
    return result
