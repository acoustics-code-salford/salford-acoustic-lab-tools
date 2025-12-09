import numpy as np
from acoustics.standards import iec_61672_1_2013
from salford_acoustic_lab_tools import weighting_filters
from salford_acoustic_lab_tools import common

def time_weighting(pressure, fs, averaging="fast", method="acoustics_module"):
    if averaging=="fast":
        integration_time = 0.125
    elif averaging=="slow":
        integration_time = 1
    else:
        raise ValueError("averaging must be either 'slow' or 'fast")
    if method=="acoustics_module":
        # TOOD: other methods could be added here?
        t, L = iec_61672_1_2013.time_weighted_sound_level(pressure, fs, integration_time)
    return t, L

def LN(L, N=10):
    return np.percentile(L,100-N)

def LAN(pressure, fs, N=90, time_weighting="slow", time_weighting_method="acoustics_module"):
    pressure = weighting_filters.A_weighting(pressure, fs)
    _, L = time_weighting(pressure,fs, averaging=time_weighting, method=time_weighting_method)
    return LN(L, N)

def LA90_F(pressure, fs):
    return LAN(pressure, fs, 90, "fast")

def LA10_F(pressure, fs):
    return LAN(pressure, fs, 10, "fast")

def LA90_S(pressure, fs):
    return LAN(pressure, fs, 90, "slow")

def LA10_S(pressure, fs):
    return LAN(pressure, fs, 10, "slow")

def LCpeak(pressure, fs):
    pressure = weighting_filters.C_weighting(pressure,fs)
    return common.dB(np.max(np.abs(pressure)), ref=2e-5)