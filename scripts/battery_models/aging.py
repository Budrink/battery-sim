"""Generic empirical aging laws; no cell, fixture or fitted coefficients.

N is accepted positive terminal charge / ORIGINAL nominal charge. Capacity
retention is an observation model, not a microscopic R1 inventory. Calendar
and cycle fits must not be added blindly: a cycle fit may include calendar loss.
The functions retain complex-step differentiation for parameter identification.
"""
import numpy as np


def cycle_hazard(n, epsilon, tau, knee, power, family='log_power'):
    """C/C0 = exp(-H); coefficients and exposure units belong to the model."""
    n = np.asarray(n)
    if family == 'log_power':
        slow = np.log1p(n / tau)
    elif family == 'saturation_power':
        slow = -np.expm1(-n / tau)
    else:
        raise ValueError('Unknown cycle aging family: ' + family)
    return epsilon * tau * slow + (n / knee) ** power


def calendar_hazard(days, nominal_charges, rate, tau, beta, epsilon, family='power'):
    days = np.asarray(days)
    if family == 'linear':
        clock = days
    elif family == 'log':
        clock = tau * np.log1p(days / tau)
    elif family == 'power':
        clock = tau * np.expm1(beta * np.log1p(days / tau)) / beta
    else:
        raise ValueError('Unknown calendar aging family: ' + family)
    return rate * clock + epsilon * np.asarray(nominal_charges)


def resistance_ratio(features, coefficients):
    """Dimensionless R/R0; observation duration remains part of the model."""
    return np.exp(np.asarray(features) @ np.asarray(coefficients))
