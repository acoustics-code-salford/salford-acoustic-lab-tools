import numpy as np
from scipy.signal import hilbert, resample

from ..common.common_functions import dB, unwrap


def moore_glasberg(x, c=1, a=0.02, threshold=2e-5):
    p0 = 2e-5
    return c * ((x**2 / p0**2) ** a - (threshold**2 / p0**2) ** a)


def instantaneous_frequency(x, fs=16000):
    """
    Compute the instantaneous frequency of a signal using the Hilbert transform.

    Args:
        x (torch.Tensor): Input signal tensor.

    Returns:
        torch.Tensor: Instantaneous frequency of the input signal.
    """
    x = hilbert(x)
    x = unwrap(np.angle(x))
    x = (fs / (2 * np.pi)) * np.diff(x, n=1, axis=-1)
    return np.abs(x)


def spectral_slope(
    x, fs=48000, lower=63, upper=16e3, scale="octave", resample_spectrum=False
):
    if not scale in ["linear", "octave", "decade"]:
        raise NotImplementedError(f"{scale} frequency scale is not implemented")
    if len(np.array(x).shape) > 1:
        raise NotImplementedError(
            f"dimensions greater than 1 not implemented (dim = {len(np.array(x).shape)})"
        )
    x = np.abs(np.fft.rfft(x))
    x = dB(x, ref=x.max())[1:]
    if resample_spectrum:
        sig_len = 128
        x = resample(x, sig_len)
    else:
        sig_len = len(x)
    frq = np.fft.rfftfreq(sig_len * 2, 1 / fs)[1:]
    bands = np.where((frq >= lower) * (frq <= upper))[0]
    match scale:
        case "octave":
            frq = np.log2(frq)
        case "decade":
            frq = np.log10(frq)

    b, a = np.polyfit(frq[bands], x[bands], 1)

    match scale:
        case "octave":
            frq = 2 ** (frq)
        case "decade":
            frq = 10 ** (frq)

    return b


def spectral_centroid(x, fs=48000):
    f = np.fft.rfftfreq(len(x), 1 / fs)
    x = np.fft.rfft(x)
    x = np.abs(x)
    return np.sum(f * x) / np.sum(x)


if __name__ == "__main__":
    from salford_acoustic_lab_tools.common.common_functions import dB

    fs = 48000
    l = int(0.5 * fs)
    from matplotlib import pyplot as plt
    from scipy.signal import butter, lfilter

    for i in [1, 2]:
        min_f = (1 / (l / fs)) * 100
        b, a = butter(i, (min_f) / (fs / 2), "low", output="ba")
        x = np.random.uniform(-1, 1, l)

        x = lfilter(b, a, x)
        print(
            f"spectral slope of N(0, 0,02) {l} samples at {fs}Hz with {i} order butterworth at {min_f}Hz is:"
        )
        for scale in ["linear", "octave", "decade"]:
            if scale == "linear":
                hz = "hz"
            else:
                hz = scale
            print(f"{spectral_slope(x, scale=scale, resample_spectrum=True)} dB/{hz}")

    plt.xscale("log")
