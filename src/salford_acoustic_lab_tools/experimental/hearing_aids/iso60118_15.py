import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import convolve

from ...feature_extraction.time_domain_features import gcc_delay
from ...weighting_filters.weighting_filters_functions import (
    ThirdOctaveFilterbank as TOFB,
)
from ..data_types import dB
from ..slm_funcs import rms

#NOTE: This code is very unoptimised and slow. it is intended to follow
# BS EN 60118-15:2012 for readability and compliance with the algorithm
# Future speed up may be possible - experimental dB class might be the issue

def align(input_signal, output_signal):
    delta_tau = gcc_delay(output_signal, input_signal)
    input_signal = convolve(input_signal, delta_tau)[:-(len(delta_tau)-1)]
    return (input_signal, output_signal)

def segment_125ms(x, fs = 48000):
    chunk_size = int(fs * .125)
    excess = len(x) % chunk_size
    if excess==0:
        return x.reshape([chunk_size, -1]).T
    else:
        pad_len = chunk_size - excess
        return np.concatenate([x, np.zeros(pad_len)]).reshape([chunk_size, -1]) 

def ltass(x, fs = 48000):
    filterbank = TOFB(fs)
    x = [s for s, f in zip(filterbank(x), filterbank.freqs) if f >=250 and f <=6300]
    return dB([dB(np.abs(s) + 2e-32, dBtype="dBSPL").mean().to_linear() for s in x], dBtype = "dBSPL")

def segment_level(x, fs = 48000):
    filterbank = TOFB(fs)
    x = filterbank(x)
    y = []
    for s in x:
        segmented = segment_125ms(s, fs)
        levels = dB([dB(seg, dBtype = "dBSPL").mean().to_linear() for seg in segmented], dBtype = "dBSPL").value
        y.append(levels)    
    return np.array(y)

def find_percentiles(x, fs = 48000):
    return { 30 : np.where(x > np.quantile(x, .3))[0] ,
             65 : np.where(x > np.quantile(x, .65))[0] ,
             99 : np.where(x > np.quantile(x, .99))[0]
            }

def characterise(unamplified, amplified, fs = 48000):
    unamplified, amplified = align(unamplified, amplified)
    ltass_unamplified = ltass(unamplified, fs = fs).value
    ltass_amplified = ltass(amplified, fs = fs).value
    segmented_unamplified =  segment_level(unamplified, fs = fs)
    segmented_amplified = segment_level(amplified, fs = fs)
    percentiles = find_percentiles(segmented_unamplified, fs = fs)
    output = {}
    freqs = [freq for freq in TOFB(fs).freqs if freq >= 250 and freq <= 6500]
    output['ltass'] = {f: (a - u).item() for a, u, f in zip(ltass_amplified, ltass_unamplified, freqs)}
    for p in list(percentiles.keys()):
        output[p] = {}
        for i, f in enumerate([freq for freq in freqs]):
            segment_gains = segmented_amplified[i][percentiles[p]] - segmented_unamplified[i][percentiles[p]]
#NOTE: BS EN 60118-15:2012 pp23 specifies averaging the decibel values *not* linear gains
# This is not a bug!
            gain = np.mean(segment_gains)
            output[p][f] = gain
    return output


