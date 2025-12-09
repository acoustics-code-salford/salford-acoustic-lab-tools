import numpy as np
from matplotlib import pyplot as plt


def encoding_coefs(az, el):
    return np.array(
        [[1, np.cos(az) + np.cos(el), np.sin(az) + np.cos(el), np.sin(el)]]
    ).T


def covar(x):
    return x @ x.T


if __name__ == "__main__":

    fs = 44100
    f_tone = 5
    signal_length = 1
    n_channels = 4
    sigtype = "impulse"  # tone, noise, noiseburst, impulse
    match sigtype:
        case "tone":
            signal = np.sin(np.linspace(0, np.pi * 2 * f_tone, signal_length * fs))
        case "noise":
            signal = np.random.normal(0, 1, signal_length * fs)
        case "noiseburst":
            signal = np.random.normal(0, 1, signal_length * fs)
            for i in np.arange(0, fs * signal_length, (fs * signal_length) // 5):
                signal[i : (i + (fs * signal_length) // 10)] = 0
        case "impulse":
            signal = np.zeros(signal_length * fs)
            signal[np.arange(0, signal_length * fs, (signal_length * fs) // 20)] = 20
    fig, ax = plt.subplots(4, 8)
    fig_f, ax_f = plt.subplots(4, 8)
    for i in np.arange(4):
        corrnoise = 0 * np.random.normal(
            0, 0.5, len(signal)
        )  # correlated noise (same in all channels) - play with this level
        print(f"level is {i}")
        for az, a, a_f in zip(np.linspace(0, 2 * np.pi, 8), ax[i], ax_f[i]):
            uncorr_noise = 1 * np.random.normal(
                0, 0.5, [4, len(signal)]
            )  # uncorrelated noise (different in all channels) - play with this level
            encoded_signal = (
                (i / len(ax) * signal * encoding_coefs(az, 0))
                + (
                    -0.25
                    * np.sin(
                        np.pi + np.linspace(0, np.pi * 4 * f_tone, signal_length * fs)
                    )
                    * encoding_coefs(0.5 * np.pi, 0)
                )
                + +np.stack([corrnoise] * 4)
                + uncorr_noise
            )
            cv = covar(encoded_signal)
            cv = cv / np.linalg.norm(cv)
            denoise = cv @ encoded_signal
            cv_f = covar(np.fft.fft(encoded_signal))
            a.imshow(cv)
            a_f.imshow(np.abs(cv_f))
            print(
                f"{az} : {np.arctan2(*np.diag(np.linalg.pinv(encoded_signal @ denoise.T))[1:3][::-1])},"
            )
            vec = np.diag(cv).copy()
            vec /= np.linalg.norm(vec)

            f, a = plt.subplots(2, 1)
            a[0].plot(encoded_signal.T, alpha=0.2)
            a[1].plot(denoise.T, alpha=0.2)
            plt.show()
