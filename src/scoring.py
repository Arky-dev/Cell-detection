import numpy as np


def _ramp(val, low, high):
    
    return float(np.clip((val - low) / (high - low + 1e-8), 0.0, 1.0))


def _gaussian_score(val, mean, std_low, std_high = None):

    if std_high is None:
        std_high = std_low
    std = std_low if val <= mean else std_high
    return float(np.exp(-0.5 * ((val - mean) / (std + 1e-8)) ** 2))