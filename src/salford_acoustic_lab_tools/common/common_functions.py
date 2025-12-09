import numpy as np
import pandas as pd
from scipy.io import loadmat as scipy_loadmat
from h5py import File as h5py_File

# dB
def dB(x, type="amplitude", ref=1):
    """Parameters
    ----------
    x : array_like or scalar
        Input linear value(s). For `type="amplitude"` this is an amplitude ratio;
        for `type="power"` this is a power ratio. Can be a NumPy array or scalar.
    type : {"amplitude", "power"}, optional
        Specifies whether `x` represents an amplitude ratio or a power ratio.
        - **"amplitude"**: uses 20 * log10(x / ref) (default).
        - **"power"**: uses 10 * log10(x / ref).
    ref : scalar, optional
        Reference value for the ratio (default 1). For example, use `ref=1` for
        relative ratios or `ref=V_ref` / `P_ref` to compute dB relative to a
        specific reference level.

    Returns
    -------
    ndarray or float
        The input converted to decibels. Returns a NumPy array if `x` is array-like,
        otherwise returns a scalar.

    Notes
    -----
    - Inputs must be positive; non-positive values will produce `-inf` or `nan`.
    - This function does not enforce type checking on `x`; passing a NumPy array is
      the typical usage.
    """

    if type == "amplitude":
        s = 20
    if type == "power":
        s = 10
    return s * np.log10(x / ref)


def dBspl(x):
    return dB(x, type="amplitude", ref=2e-5)


def dBw(x):
    return dB(x, type="power", ref=10e-12)


# TODO: other dBs, dB sum, sum dB bands, leq


# rms
def rms(x, dim=None):
    """RMS of a signal

    Args:
        x (_type_): _description_
        dim (int, optional): axis to perform calculation accross

    Returns:
        _type_: rms of signal
    """
    if dim == None:
        return np.sqrt(np.mean(x**2))
    else:
        return np.sqrt(np.mean(x**2, dim=dim))


def spectrum_to_third_octave(
    spectrum,
    freqs,
    min_f=63,
    n_bands=43,
    return_pandas=False,
):
    """_summary_

    Args:
        spectrum (_type_): real-valued positive frequency linear fft magnitude of a signal
        freqs (_type_): frequencies of the fft bins (i.e. np.fft.rfftfreq)
        min_f (int, optional): Lowest frequency to output. Defaults to 63.
        n_bands (int, optional): number of 3rd octave bands. Defaults to 43.
        return_pandas (bool, optional): If True returns pandas rather than tuple. Defaults to False.

    Returns:
        tuple: (f_bands, linear_magnitude)
    """
    fc = 10 ** (0.1 * (np.arange(1, n_bands)))
    fc = fc[fc >= min_f]
    fd = 10**0.05
    f_upper = fc * fd
    f_lower = fc / fd
    third_octave = []
    for c, u, l in zip(fc, f_upper, f_lower):
        third_octave.append(
            np.mean(
                np.abs(
                    np.array(spectrum)[
                        (np.round(freqs) > np.round(l))
                        * (np.round(freqs) < np.round(u))
                    ]
                )
            )
        )
    if return_pandas:
        third_oct = pd.DataFrame(
            [
                np.round(fc, 1),
                third_octave,
                np.round(dB(np.array(third_octave)), 1),
            ]
        )
        third_oct.index = ["Frequency", "SPL", "SPL dB"]
        return third_oct
    else:
        return round(fc, 1), third_octave


def unwrap(phase):
    """
    Unwraps the phase along the last dimension.

    Args:
        phase (arraylike): Input tensor containing wrapped phase values in radians.

    Returns:
        arraylike: Unwrapped phase values.
    """
    diff = np.diff(phase, axis=-1)
    jumps = (diff > (0.5 * np.pi)) ^ (diff < -(0.5 * np.pi))
    correction = np.cumsum(jumps * (-1 * np.pi), axis=-1)
    unwrapped_phase = np.concatenate([phase[:1], phase[1:] + correction], axis=-1)

    return unwrapped_phase


def loadmat(path):
    try:
        return scipy_loadmat(path)
    except Exception as e:
        if "HDF5" in str(e):
            with h5py_File(path, "r") as f:
                def _recursively_load_dict_contents(h5file, key):
                    ans = {}
                    for k, v in h5file[key].items():
                        if isinstance(v, h5py_File):
                            ans[k] = _recursively_load_dict_contents(h5file, key + "/" + k)
                        else:
                            ans[k] = np.array(v)
                    return ans

                return _recursively_load_dict_contents(f, "/")
        else:
            raise e
