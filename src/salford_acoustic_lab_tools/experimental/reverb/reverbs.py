import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import butter, lfilter


def random_foa_encoders(length, fs):
    n_samples = int(length * fs)
    v = np.random.normal(0, 1, (n_samples, 3))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = np.concatenate([np.ones([n_samples, 1]), v], axis=1)
    return v.T


def poisson_reverb(t60, fs, length, density=1, ambisonic=True, noisy=True):
    n_samples = int(length * fs)
    reverb = (
        np.random.poisson(density, n_samples).T * random_foa_encoders(length, fs)
        if ambisonic
        else np.random.poisson(density, n_samples)
        * np.sign(np.random.choice([-1, 1], n_samples))
    )

    decay = np.exp(-np.arange(n_samples) / (t60 * fs / np.log(1000)))
    if noisy:
        decay *= np.random.normal(0.5, 1, n_samples)

    return reverb * decay


if __name__ == "__main__":
    rv = poisson_reverb(t60=0.750, fs=48000, length=1, density=0.05)
    b, a = butter(
        1, 1000 / (48000 / 2), btype="low"
    )  # this for basic frequency dependence
    rv = lfilter(b, a, rv, axis=-1)
    fig, ax = plt.subplots(4)
    for i in range(4):
        ax[i].plot(rv[i])
    plt.show()
