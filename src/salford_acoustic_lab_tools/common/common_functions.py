import numpy as np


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
        x (Arraylike): _description_
        dim (int, optional): axis to perform calculation accross

    Returns:
        float : rms of signal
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
    """converts a FFT based spectrum to 3rd octave values

    Args:
        spectrum (Arraylike): real-valued positive frequency linear fft magnitude of a signal
        freqs (Arraylike): frequencies of the fft bins (i.e. np.fft.rfftfreq)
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
        import pandas as pd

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
        return np.round(fc, 1), np.array(third_octave).squeeze()

def pad(input, window_size : int, direction : str = "end") -> np.array:
    """pads a numpy array to have the size defined in window_size

    Args:
        input (Arraylike): input signal
        window_size (int): size of the output. must be larger than the input
        direction (str, optional): where to put the padding, either "both", "end" or "start". Defaults to "end".

    Returns:
        np.array: _description_
    """
    try:
        assert window_size > input.size
    except AssertionError:
        raise ValueError("window size must be greater than input size")
    shortfall = window_size - input.size
    try:
        assert direction in ["start", "end", "both"]
    except AssertionError:
        raise ValueError("direction needs to be 'start', 'end' or 'both'")
    if direction == "start":
        return np.concatenate((np.zeros(shortfall), input))
    if direction == "end":
        return np.concatenate((np.zeros(shortfall), input))
    if direction == "both":
        return np.concatenate((np.zeros(shortfall//2), input, np.zeros(shortfall//2)))
        

def unwrap(phase):
    """
    Unwraps the phase along the last dimension.

    Args:
        phase (arraylike): Input tensor containing wrapped phase values in radians.

    Returns:
        arraylike: Unwrapped phase values.
    """

    return np.unwrap(phase, axis=-1)


def loadmat(path):
    """Loading of Matlab files with safe fallback to H5 for large files/new file type

    Args:
        path (Pathlike): can be str or pathlib.Path

    Raises:
        e: NotImplementedError

    Returns:
        Arraylike: numpy array containing data from the MAtlab file
    """
    import h5py
    from scipy.io import loadmat as scipy_loadmat

    try:
        return scipy_loadmat(path)
    except NotImplementedError as e:
        try:
            with h5py.File(path, "r") as f:
                def _recursively_load(h5obj):
                    # Datasets -> numpy arrays
                    if isinstance(h5obj, h5py.Dataset):
                        try:
                            return h5obj[()]
                        except Exception:
                            return np.array(h5obj)
                    # Groups / File -> dict
                    if isinstance(h5obj, (h5py.Group, h5py.File)):
                        out = {}
                        for k, v in h5obj.items():
                            out[k] = _recursively_load(v)
                        # include attributes
                        if getattr(h5obj, "attrs", None):
                            for ak, av in h5obj.attrs.items():
                                out[f"@attr_{ak}"] = np.array(av)
                        return out
                    # Fallback
                    return np.array(h5obj)

                result = {}
                for key in f.keys():
                    result[key] = _recursively_load(f[key])
                return result
        except Exception:
            # If h5py also fails, re-raise the original scipy error to keep
            # the helpful message.
            raise e
