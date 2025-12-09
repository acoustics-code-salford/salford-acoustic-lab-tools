import numpy as np
from numba import njit
from scipy.signal import butter, filtfilt, hilbert

from ..feature_extraction.spectral_features import instantaneous_frequency

def gcc_delay(x, y):
    x = np.fft.fft(x)
    y = np.fft.fft(y)
    R = x * np.conj(y)
    R /= np.abs(R) + 1e-10
    return np.fft.ifft(R).real    

@njit()
def crest_factor(x):
    return np.max(np.abs(x)) / (np.mean(np.abs(x)) + 1e-10)


def modulation_depth(x, fs=16000):
    x = hilbert(x)
    x = np.abs(x)
    b, a = butter(1, (20 / fs) * 2, btype="low")
    x = filtfilt(b, a, x)
    return 20 * np.log10(np.max(np.abs(x)) / np.min(2e-32 + np.abs(x)))


def modulation_crest(x, fs=16000):
    x = hilbert(x)
    x = np.abs(x)
    b, a = butter(1, (20 / fs) * 2, btype="low")
    x = filtfilt(b, a, x)
    return np.max(x) / np.mean(x)


def modulation_frequency(x, fs=16000):
    x = hilbert(x)
    x = np.abs(x)
    b, a = butter(1, (20 / fs) * 2, btype="low")
    x = filtfilt(b, a, x)
    f = instantaneous_frequency(x, fs)
    return f
