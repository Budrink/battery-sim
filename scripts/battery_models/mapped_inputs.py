"""Disk-backed, exact experiment arrays for memory-limited offline fitting.

Only storage changes: dtype, shape and every sample are retained. Temporary
files live on the experiment filesystem, not a potentially memory-backed /tmp.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import issparse


class MappedInputs:
    def __init__(self, directory, threshold_bytes=65536):
        self.directory = TemporaryDirectory(prefix='.mapped-inputs-', dir=directory)
        self.threshold_bytes = threshold_bytes
        self.arrays = 0
        self.bytes = 0

    def map(self, value):
        if isinstance(value, np.memmap):
            return value
        if isinstance(value, np.ndarray):
            if value.nbytes < self.threshold_bytes or value.dtype.hasobject:
                return value
            path = Path(self.directory.name) / f'{self.arrays}.npy'
            np.save(path, value, allow_pickle=False)
            mapped = np.load(path, mmap_mode='r', allow_pickle=False)
            self.arrays += 1
            self.bytes += value.nbytes
            return mapped
        if issparse(value):
            for name in ('data', 'indices', 'indptr', 'row', 'col'):
                if hasattr(value, name):
                    setattr(value, name, self.map(getattr(value, name)))
        elif isinstance(value, dict):
            for key in value:
                value[key] = self.map(value[key])
        elif isinstance(value, list):
            for index in range(len(value)):
                value[index] = self.map(value[index])
        elif isinstance(value, tuple):
            return tuple(self.map(item) for item in value)
        return value
