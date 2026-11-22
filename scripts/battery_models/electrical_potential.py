"""Signed fresh series-drop correction shared by offline forcing adapters.

This is not an OCV estimator: aged impedance and dynamic polarization remain
in the measured terminal potential. No capacity target enters the correction.
"""
import numpy as np


def remove_fresh_series_drop(voltage, current, temperature, r_25, theta_r):
    voltage, current, temperature = np.broadcast_arrays(voltage, current, temperature)
    if (r_25 <= 0 or not np.isfinite(r_25 + theta_r)
            or np.any(temperature <= -273.15)
            or not np.isfinite(voltage + current + temperature).all()):
        raise ValueError('Invalid series-potential boundary')
    resistance = r_25 * np.exp(theta_r * (298.15 / (temperature + 273.15) - 1))
    return voltage - current * resistance
