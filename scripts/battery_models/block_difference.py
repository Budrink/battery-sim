"""Serial finite differences in residual-block order.

Independent experiment residuals concatenate without cross-cell reductions.
Finishing all parameter probes for one cell keeps its disk-backed arrays hot,
instead of rereading the complete experiment collection for every column.
"""
import numpy as np

from .bounded_difference import jacobian


def evaluate(blocks, point, lower, upper, relative_step=1e-5):
    return np.vstack([
        jacobian(block, lower, upper, relative_step, central=True)(point)
        for block in blocks
    ])
