import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, chirp, lfilter, resample_poly

# from sine_sweeps import plot_spectrum


def generate_forward_sine_sweep(fs, f1, f2, duration):
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    sweep = chirp(t, f0=f1, f1=f2, t1=duration, method="logarithmic")
    return t, sweep


def generate_inverse_sine_sweep(fs, f1, f2, duration):
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    R = np.log(f2 / f1)
    k = np.exp((t * R) / duration)
    w = np.ones(len(t))
    sweep = (chirp(t, f0=f1, f1=f2, t1=duration, method="logarithmic"))[::-1] / k
    return t, sweep


def generate_fft_inverse(x):
    Y = 1 / np.fft.fft(x)
    return Y


def generate_inverse_filter(f1, f2, fs=48000, T=15, level=-12):
    g = 10 ** (0.05 * level)
    t = np.linspace(0, 1, T * fs)
    R = np.log(f2 / f1)
    return np.flip(np.exp(np.linspace(0, T, len(t)) * R / T)) / 2


if __name__ == "__main__":
    from librosa.feature import melspectrogram
    from matplotlib import pyplot as plt

    fs = 32000
    f1 = 1
    f2 = 16000
    duration = 5
    upsample = 1
    g = 10 ** (0.05 * -12)
    t, x = generate_forward_sine_sweep(fs, f1, f2, duration)
    plt.imshow(melspectrogram(y=x), origin="lower")
    plt.show()
    # stimulus
    x = np.concatenate([np.zeros(1 * fs), x, np.zeros(1 * fs)])
    # make attenuated output
    y = np.copy(x) * g
    # add some distortion
    # y = np.arctan(x * 25.0)
    # zero pad
    y = np.concatenate([y, np.zeros(len(x) - len(y))])
    # filter
    lp = butter(10, 0.15, "low")
    y = lfilter(lp[0], lp[1], y)
    h = np.fft.fft(y) * generate_fft_inverse(x)
    wavfile.write("log_sweep_1_16k_32khz.wav", fs, x)

    wavfile.write("signal_log_1_8k.wav", fs, y)
    # plot_spectrum(h, fs)
    outsignal = np.roll(np.fft.ifft(h), len(x) // 2).astype("float32")
    wavfile.write("irs.wav", fs, outsignal)
    plt.plot(outsignal)
    plt.show()
    plt.imshow(melspectrogram(y=outsignal), origin="lower")
    plt.show()
    plt.semilogx(
        np.fft.rfftfreq(len(outsignal), 1 / fs),
        20 * np.log10(np.abs(np.fft.rfft(outsignal))),
    )
    plt.ylim([-60, 0])
    plt.show()
