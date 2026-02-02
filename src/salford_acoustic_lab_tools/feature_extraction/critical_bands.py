import numpy as np


def bark(f, method="bark"):
    if method == "bark":
        13 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500) ** 2)
    if method == "traunmuller":
        return ((26.81 * f) / (1960 + f)) - 0.53
    if "wang":
        return 6 * np.arcsinh(f / 600)
    else:
        raise ValueError(f"method {method} not supported")

def inverse_bark(z, method = "wang"):
    if "wang":
        return 600 * np.sinh(z / 6)
    else:
        raise ValueError(f"method {method} not supported")


def critical_band_width(f0):
    return 25 + 75 * (1 + 1.4 * (f0 / 1000) ** 2) ** 0.69


def upper_band_limit(f0):
    if f0 < 0:
        raise ValueError("ECMA 418-1 does not permit f_0 below 89.1Hz")
    elif f0 < 500:
        return f0 + critical_band_width(f0) / 2
    else:  # f0 < 11200:
        return lower_band_limit(f0) + critical_band_width(f0)
    # else:
    #    raise ValueError("ECMA 418-1 does not permit f_0 above 11.2KHz")


def lower_band_limit(f0):
    delta_f = critical_band_width(f0)
    if f0 < 0:
        raise ValueError("ECMA 418-1 does not permit f_0 below 89.1Hz")
    elif f0 < 500:
        return f0 - (delta_f / 2)
    else:  # f0 < 11200:
        # this is the calculation in the standard. produces incorrect values
        return -(delta_f / 2) + ((delta_f**2 + (4 * f0**2)) ** 0.5) / 2

    # else:
    #    raise ValueError("ECMA 418-1 does not permit f_0 above 11.2KHz")


def critical_band(f0):
    return lower_band_limit(f0), critical_band_width(f0), upper_band_limit(f0)
