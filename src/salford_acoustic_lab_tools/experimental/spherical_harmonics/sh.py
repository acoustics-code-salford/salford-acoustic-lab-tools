import numpy as np
from matplotlib import pyplot as plt
from scipy.special import factorial, lpmv


def normalisation(l, m):
    if not isinstance(l, (int, np.integer)) or l < 0:
        raise ValueError("l must be a non-negative integer")
    m = np.asarray(m)
    if not np.issubdtype(m.dtype, np.integer):
        raise ValueError("m must be an integer")
    m = np.abs(m)
    if np.any(m > l):
        raise ValueError(f"|m| must be <= l, l = {l}, |m| = {m}")
    delta = np.where(m == 0, 1, 0)
    a = 2 - delta
    b = (2 * l + 1) / (4 * np.pi)
    c = factorial(l - m) / factorial(l + m)
    return np.sqrt(a * b * c)


def P(theta, l, m):
    if not isinstance(l, (int, np.integer)) or l < 0:
        raise ValueError("l must be a non-negative integer")
    m = np.asarray(m)
    if not np.issubdtype(m.dtype, np.integer):
        raise ValueError("m must be an integer")
    m = np.abs(m)
    if np.any(m > l):
        raise ValueError(f"|m| must be <= l, l = {l}, |m| = {m}")
    x = np.cos(theta)
    if m.ndim:
        x = x[(...,) + (None,) * m.ndim]
    return normalisation(l, m) * lpmv(m, l, x)


def Y(theta, phi, l, m):
    m = np.asarray(m)
    if m.ndim:
        phi = np.asarray(phi)[(...,) + (None,) * m.ndim]
    angular_part = np.where(m >= 0, np.cos(m * phi), np.sin(np.abs(m) * phi))
    return P(theta, l, m) * angular_part


def real_sh(theta, phi, l, m):
    return Y(theta, phi, l, m)


if __name__ == "__main__":
    thetas = np.linspace(0, 2 * np.pi, 100)
    cmplx = np.exp(1j*thetas)
    for order in np.arange(1, 2):
        foa = Y(0.25 * np.pi, 0.25 * np.pi, order, np.arange(-order, order+1))
        x = np.zeros(len(cmplx), dtype = "complex128")
        for i in np.arange(0, foa.shape[0]):
            x += cmplx * foa[i]
            print(x.max())
        plt.plot(x.real, x.imag, "--")

    plt.legend()
    plt.show()
