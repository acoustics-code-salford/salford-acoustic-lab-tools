import numpy as np
from scipy import fft, integrate, io, signal
from tqdm import tqdm

from ..dsp.filters import LPF
from ..weighting_filters.weighting_filters_functions import AWeighting as AWF

fast_time_constant = 0.125
slow_time_constant = 1
p0 = 2 * 10**-5
fudge_factor = 47.1784


def ms_to_samples(ms, fs) -> float:
    return int(0.001 * ms * fs)


def s_to_samples(s, fs) -> float:
    return int(s * fs)


def pad(input, window_size) -> np.array:
    shortfall = window_size - input.size
    return np.concatenate((np.zeros(shortfall), input))


def get_window(input_vector, sample, window_size) -> np.array:
    assert len(input_vector.shape) == 1
    assert sample < input_vector.size
    assert sample > -1
    sample_start = sample - window_size
    input_length = input_vector.size
    # TODO: make bidirectional
    return pad(input_vector[np.clip(sample_start, 0, None) : sample], window_size)


def rms(x):
    return np.sqrt(np.mean(x**2))


def dB(x, base = 20, ref=1):
    return base * np.log10(np.abs(x) / ref)


def dB2lin(x):
    return 10 ** (np.abs(x) / 20)


def time_weighted_average(input_vector, time_constant, fs):
    t = int(s_to_samples(np.pi * time_constant, fs))
    kernel = np.exp(-np.linspace(0, np.e, t))[::-1]
    x = input_vector**2
    return np.array(
        [
            integrate.simpson(kernel * get_window(x, sample, t))
            for sample in tqdm(np.arange(input_vector.size), total=input_vector.size)
        ],
        dtype="float",
    ) / (0.5 * (t + 1))


def time_weighted_average_iir(input_vector, time_constant, fs):
    try:
        filter = LPF(cutoff_freq=1 / time_constant, fs = fs, order=1)
        return np.sqrt(filter(np.abs(input_vector)**2))        
    except ValueError as e:
        print(e)


def time_weighted_average_conv(input_vector, time_constant, fs):
    t = int(s_to_samples(np.pi * time_constant, fs))
    kernel = np.exp(-np.linspace(0, np.e, t))
    x = input_vector**2
    return signal.convolve(kernel, x, method="fft") / (0.5 * (t + 1))


def lzf(input_vector, fs, method = "iir"):
    if method == "integration":
        return time_weighted_average(input_vector, fast_time_constant, fs) 
    elif method == "iir":
        return time_weighted_average_iir(input_vector, fast_time_constant, fs)
    elif method == "convolution":
        return time_weighted_average_conv(input_vector, fast_time_constant, fs)
    else:
        raise ValueError(f"method {method} is not supported, use 'integration', 'iir', or 'convolution'")

def laf(x, fs):
    x = AWF(fs)(x)
    return lzf(x, fs, method = "iir")


#def lk9f(input_vector):
#    k9_weighted_input = signal.lfilter(k9_weight[0], k9_weight[1], input_vector)
#    return dB(time_weighted_average(k9_weighted_input, fast_time_constant), p0**2)


def lzs(input_vector, fs, method = "iir"):
    if method == "integration":
        return time_weighted_average(input_vector, slow_time_constant, fs) 
    elif method == "iir":
        return time_weighted_average_iir(input_vector, slow_time_constant, fs)
    elif method == "convolution":
        return time_weighted_average_conv(input_vector, slow_time_constant, fs)
    else:
        raise ValueError(f"method {method} is not supported, use 'integration', 'iir', or 'convolution'")

def las(x, fs):
    x = AWF(fs)(x)
    return lzs(x, fs, method = "iir")
