# Implementation of Farina 2001
# Performs simultaneous measurement of frequency response and THD. For just linear frequency response, use impulse[0].
#

import math

import numpy as np
from librosa.effects import pitch_shift
from matplotlib import pyplot as plt
from scipy.io import wavfile  # replace with soundfile
from scipy.signal import butter, fftconvolve, lfilter, resample, resample_poly
from scipy.signal.windows import hann

from ..common import pad, rms
from .sine_sweeps import generate_forward_sine_sweep


def lin2log(x, fs, duration, upsample):
    x_us = resample_poly(x, upsample, 1)
    t_us = np.linspace(1, duration, int(fs * duration * upsample), endpoint=False)
    n = 1 - np.diff(np.log10(t_us))
    n = np.concatenate([[n.min()], n])

    ticks = np.round((n * t_us * fs)).astype("int")
    x_us = x_us[ticks]
    aa_filter = butter(4, ((fs / 2.5) / (fs * upsample)), "low")
    x_us = lfilter(aa_filter[0], aa_filter[1], x_us)
    x = resample_poly(x_us, 1, upsample)
    return x


def delta_t(fs, duration, harmonic_N, f0, f1):
    return fs * duration * (np.log(harmonic_N + 1) / np.log(f1 / f0))


def find_nearest(array, value):
    idx = np.searchsorted(array, value, side="left")
    if idx > 0 and (
        idx == len(array)
        or math.fabs(value - array[idx - 1]) < math.fabs(value - array[idx])
    ):
        return array[idx - 1]
    else:
        return array[idx]


def shift_spectrum(spectrum, frequency, fs=16000, direction="down"):
    d = 1 if direction == "up" else -1
    f = np.linspace(0, fs / 2, len(spectrum))
    nearest_f = find_nearest(f, frequency)

    nearest_index = np.arange(len(spectrum))[np.where(f == nearest_f)][0]

    print(nearest_f, nearest_index)
    shifted_frequency = np.roll(spectrum, d * nearest_index)
    if d < 0:
        shifted_frequency[-nearest_index:] = 0
    if d > 0:
        shifted_frequency[:nearest_index] = 0
    return shifted_frequency


def stretch_spectrum(spectrum, factor):
    new_spectrum = resample(spectrum, int(len(spectrum) * factor))
    return new_spectrum[-len(spectrum) :]


# should this move to plotting? it's only relevent to harmonic distortion analysis? but it is plotting
def plot_magnitude(x, y, return_value=False, h_no=0, fs=32000, smoothing=256, normalise = False):
    win_x = hann(len(x))
    win_y = hann(len(y))
    mag = np.abs(np.fft.rfft(x * win_x) / rms(win_x))
    refmag = np.abs(np.fft.rfft(y * win_y) / rms(win_y))
    rmag = np.abs(resample(mag, smoothing + 1))
    refmag = np.abs(resample(refmag, smoothing + 1))

    rmag = 20 * np.log10(rmag)  # / refmag)
    r_refmag = 20 * np.log10(refmag)
    if normalise:
        rmag = -(r_refmag - rmag)
    f = np.fft.rfftfreq(smoothing * 2, d=1 / fs)
    if h_no == 0:
        plt.semilogx(f, rmag, label=f"harmonic {h_no}")
    else:
        cutoff = (fs / 2) / (h_no + 1)
        plt.semilogx(
            f[np.where(f < cutoff)],
            rmag[np.where(f < cutoff)],
            label=f"harmonic {h_no}",
        )
    # plt.ylim([0, 1])
    if return_value:
        return rmag


def recursive_first_element(x):
    try:
        if len(x) > 1:
            print(len(x))
            return recursive_first_element(x[0])
        else:
            return x
    except:
        return x


def thd(v1, v2, frq_step, min=200, max=8000):
    gt = frq_step > min
    lt = frq_step < max
    idx = gt * lt
    f_window = np.where(idx)
    try:
            v1 = np.trapz(v1[f_window], frq_step[f_window])
            v2 = np.array([np.trapz(vv[f_window], frq_step[f_window]) for vv in v2])
    except:
            v1 = np.trapezoid(v1[f_window], frq_step[f_window])
            v2 = np.array([np.trapezoid(vv[f_window], frq_step[f_window]) for vv in v2])
            
    return np.sqrt(np.mean(v2**2)) / v1 * 100


def deconvolve(x, y, f1, f2, fs):
    duration = x.shape[0] / fs
    R = np.log(f2 / f1)
    xg = np.flip(x) / np.exp(np.linspace(0, duration, len(x)) * R / duration)
    print("signal maxes", np.abs(xg).max(), np.abs(y).max())
    ir = fftconvolve(xg, y)
    print("signal lengths", len(xg), len(y), len(ir))
    ir /= np.sqrt(0.5 * len(ir))
    print(
        "ir maxes",
        np.abs(ir).max(),
        xg.shape,
        ir.shape,
        np.abs(y).max() / np.abs(ir).max(),
    )
    return ir


def separate_impulses(
    ir, f1, f2, T=15, preroll=0.1, fs=48000, window_size=0.05, plot=False, resample = False
):
    peak = np.abs(ir).max()

    preroll = int(0.01 * fs)
    window_size = int(0.5 * fs)
    first_peak = np.where(np.abs(ir) == peak)[0][0] - preroll
    impulses = []
    impulses.append(ir[first_peak : (first_peak + window_size)])
    if plot:
        v1 = []
        v1.append(plot_magnitude(impulses[0], impulses[0], return_value=True))

    time_deltas = delta_t(fs, T, np.arange(11), f1, f2)

    for i in np.arange(len(time_deltas) - 1)[:10] + 1:
        factors = np.concatenate([[1 / i for i in np.arange(1, i + 1)]])
        start = int(first_peak - time_deltas[i])
        end = int(first_peak - time_deltas[i - 1])
        harmonic = ir[start:end]
        if resample:
            harmonic = resample_poly(harmonic, i + 1, 1) / (i + 1)

        if len(harmonic) < len(impulses[0]):
            harmonic = np.concatenate(
                [harmonic, np.zeros(len(impulses[0]) - len(harmonic))]
            )
        else:
            harmonic = harmonic[: len(impulses[0])]
        print(len(impulses[0]) == len(harmonic))
        impulses.append(harmonic)

        if plot:
            # plt.plot(harmonic)
            v1.append(plot_magnitude(harmonic, impulses[0], h_no=i, return_value=True))
    if plot:
        return impulses, v1
    else:
        return impulses

def volterra_convolve(signal, impulses, fs = 48000, max_harmonic = 11, anti_aliasing = .99):
    aa_filter = butter(4, anti_aliasing, "low")

    harmonic_signal = None
    for harmonic, impulse in enumerate(impulses[:max_harmonic]):
        if harmonic == 0:
            harmonic_signal = lfilter(aa_filter[0], aa_filter[1], fftconvolve(signal, impulse))
            continue
        
        shifted = fftconvolve((signal ** (harmonic+1)), impulse, mode = "full")
        shifted = lfilter(aa_filter[0], aa_filter[1], shifted)
        harmonic_signal += shifted
    return harmonic_signal

def taylor_convolve(signal, impulses, fs = 48000, max_harmonic = 5, anti_aliasing = .8):
    aa_filter = butter(4, anti_aliasing, "low")
    harmonic_signal = []
    for harmonic, impulse in enumerate(impulses[:max_harmonic]):
        if harmonic == 0:
            harmonic_signal.append(signal)
            continue
        semitones = 12 * np.log2(harmonic+1)
        #shifted = lfilter(aa_filter[0], aa_filter[1], pitch_shift(y = signal, sr = fs, n_steps=semitones)) * (harmonic+1)
        shifted = (signal ** (harmonic+1)) * (harmonic+1)
        shifted -= shifted.mean()
        harmonic_signal.append(shifted * np.abs(impulse).max())
    return lfilter(aa_filter[0], aa_filter[1], np.sum(harmonic_signal, axis = 0))

def signed_max(x):
    sgn = np.sign(x[np.abs(x)==np.abs(x).max()])
    return (np.abs(x).max() * sgn).item()