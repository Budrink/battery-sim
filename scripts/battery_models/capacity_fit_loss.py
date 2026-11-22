"""Versioned capacity objectives; raw Ah errors are never modified in reports."""
import numpy as np


def residual(error_ah, *, law='legacy', tolerance_priority=False):
    error = np.asarray(error_ah, dtype=float)
    if error.ndim != 1 or not len(error) or not np.isfinite(error).all():
        raise ValueError('Finite nonempty capacity errors required')
    z = error / .1
    if law == 'mean-square-v1':
        if tolerance_priority:raise ValueError('Mean-square loss cannot also amplify outliers')
        return z / np.sqrt(len(z))
    if law == 'soft-l1-v1':
        if tolerance_priority:
            raise ValueError('Robust loss cannot also amplify outliers')
        # Squared residual = 2 (sqrt(1 + z²) - 1). Stable near zero;
        # bounded influence above the user's 0.1 Ah scale, no point deletion.
        return z * np.sqrt(2 / (np.hypot(1., z) + 1)) / np.sqrt(len(z))
    if law != 'legacy':
        raise ValueError('Unknown capacity loss')
    normalized = z * np.sqrt(1 + z*z) if tolerance_priority else z
    return np.r_[normalized / np.sqrt(len(z)),
                 .35 * np.diff(z) / np.sqrt(max(1, len(z)-1))]
