import numpy as np
from experimental.data_types import dB


def spectral_slope(x, fs=48000, scale="octave"):
    if not scale in ["linear", "octave", "decade"]:
        raise NotImplementedError(f"{scale} frequency scale is not implemented")
    if len(np.array(x).shape) > 1:
        raise NotImplementedError(
            f"dimensions greater than 1 not implemented (dim = {len(np.array(x).shape)})"
        )
    sig_len = len(x)
    x = dB(np.abs(np.fft.rfft(x)), dBtype="dBz").value[1:]
    frq = np.fft.rfftfreq(sig_len, 1 / fs)[1:]
    match scale:
        case "octave":
            frq = np.log2(frq)
        case "decade":
            frq = np.log10(frq)

    slope, _ = np.polyfit(frq, x, 1)
    return slope


if __name__ == "__main__":
    fs = 48000
    l = 100
    from scipy.signal import butter, lfilter

    x = np.random.uniform(-1, 1, l)
    b, a = butter(1, 0.01 / fs, "low")
    x = lfilter(b, a, x)
    print(
        f"spectral slope of N(0, 0,02) {l} samples at {fs}Hz with 1st order butterworth at .01Hz is:"
    )
    for scale in ["linear", "octave", "decade"]:
        if scale == "linear":
            hz = "hz"
        else:
            hz = scale
        print(f"{spectral_slope(x, scale=scale)} dB/{hz}")
