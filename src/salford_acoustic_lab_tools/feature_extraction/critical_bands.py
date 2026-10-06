import numpy as np


def bark(f, method="bark"):
    f = np.asarray(f, dtype=float)
    if method == "bark":
        return 13 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500) ** 2)
    elif method == "traunmuller":
        return ((26.81 * f) / (1960 + f)) - 0.53
    elif method == "wang":
        return 6 * np.arcsinh(f / 600)
    else:
        raise ValueError(f"method {method} not supported")


def inverse_bark(z, method = "wang"):
    if method == "wang":
        return 600 * np.sinh(z / 6)
    else:
        raise ValueError(f"method {method} not supported")


def frequency_to_bark_matrix(
    frequencies,
    bark_centers=None,
    *,
    bark_step=1.0,
    method="wang",
    window=None,
    window_width=None,
):
    """Build a matrix mapping frequency bins to Bark bands.

    Rows correspond to Bark bands and columns to ``frequencies``. By default,
    one Bark band is created per input frequency bin. Each input bin is
    distributed across output bands according to its overlap in Bark space,
    conserving its energy. Positive frequency centers are assumed to have
    geometric bin edges; bins including zero use arithmetic edges. Windows may
    be ``"triangular"``, ``"hann"``, ``"hamming"``, or ``"gaussian"``.
    ``window_width`` is the window radius in Bark and may be a scalar or one
    value per band.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    if frequencies.ndim != 1 or frequencies.size == 0:
        raise ValueError("frequencies must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0):
        raise ValueError("frequencies must be finite and non-negative")
    if not np.isfinite(bark_step) or bark_step <= 0:
        raise ValueError("bark_step must be finite and positive")

    bark_frequencies = bark(frequencies, method=method)
    if np.unique(bark_frequencies).size != frequencies.size:
        raise ValueError("frequencies must map to distinct Bark values")

    input_order = np.argsort(frequencies)
    sorted_frequencies = frequencies[input_order]
    sorted_bark = bark_frequencies[input_order]
    if frequencies.size == 1:
        source_bark_edges = np.array(
            [sorted_bark[0] - bark_step / 2, sorted_bark[0] + bark_step / 2]
        )
    else:
        if sorted_frequencies[0] > 0:
            frequency_edges = np.empty(frequencies.size + 1)
            frequency_edges[1:-1] = np.sqrt(
                sorted_frequencies[:-1] * sorted_frequencies[1:]
            )
            frequency_edges[0] = sorted_frequencies[0] ** 2 / frequency_edges[1]
            frequency_edges[-1] = sorted_frequencies[-1] ** 2 / frequency_edges[-2]
        else:
            frequency_edges = np.empty(frequencies.size + 1)
            frequency_edges[1:-1] = (
                sorted_frequencies[:-1] + sorted_frequencies[1:]
            ) / 2
            frequency_edges[0] = max(
                0.0,
                sorted_frequencies[0]
                - (frequency_edges[1] - sorted_frequencies[0]),
            )
            frequency_edges[-1] = sorted_frequencies[-1] + (
                sorted_frequencies[-1] - frequency_edges[-2]
            )
        source_bark_edges = bark(frequency_edges, method=method)
    source_bark_widths = np.diff(source_bark_edges)

    if bark_centers is None:
        bark_edges = np.linspace(
            source_bark_edges[0], source_bark_edges[-1], frequencies.size + 1
        )
        bark_centers = (bark_edges[:-1] + bark_edges[1:]) / 2
    else:
        bark_centers = np.asarray(bark_centers, dtype=float)
        if bark_centers.ndim != 1 or bark_centers.size == 0:
            raise ValueError("bark_centers must be a non-empty one-dimensional vector")
        if not np.all(np.isfinite(bark_centers)) or np.any(np.diff(bark_centers) <= 0):
            raise ValueError("bark_centers must be finite and strictly increasing")
        if bark_centers.size == 1:
            bark_edges = np.array([source_bark_edges[0], source_bark_edges[-1]])
        else:
            bark_edges = np.empty(bark_centers.size + 1)
            bark_edges[1:-1] = (bark_centers[:-1] + bark_centers[1:]) / 2
            bark_edges[0] = min(
                source_bark_edges[0],
                bark_centers[0] - (bark_centers[1] - bark_centers[0]) / 2,
            )
            bark_edges[-1] = max(
                source_bark_edges[-1],
                bark_centers[-1] + (bark_centers[-1] - bark_centers[-2]) / 2,
            )

    if window is None:
        if window_width is not None:
            raise ValueError("window_width requires a window function")
        overlap = np.maximum(
            0.0,
            np.minimum(bark_edges[1:, np.newaxis], source_bark_edges[1:])
            - np.maximum(bark_edges[:-1, np.newaxis], source_bark_edges[:-1]),
        )
        sorted_matrix = overlap / source_bark_widths[np.newaxis, :]
        matrix = np.zeros((bark_centers.size, frequencies.size), dtype=float)
        matrix[:, input_order] = sorted_matrix
        return matrix

    if not isinstance(window, str):
        raise ValueError("window must be a supported window name or None")
    window = window.lower()
    if window not in {"triangular", "hann", "hamming", "gaussian"}:
        raise ValueError(f"window {window!r} is not supported")

    if window_width is None:
        if sorted_bark.size == 1:
            widths = np.full(bark_centers.size, bark_step, dtype=float)
        else:
            widths = np.interp(
                bark_centers,
                sorted_bark,
                source_bark_widths,
                left=source_bark_widths[0],
                right=source_bark_widths[-1],
            )
    else:
        widths = np.asarray(window_width, dtype=float)
        if widths.ndim == 0:
            widths = np.full(bark_centers.size, widths.item(), dtype=float)
        if widths.ndim != 1 or widths.size != bark_centers.size:
            raise ValueError("window_width must be a scalar or have one value per Bark band")
    if not np.all(np.isfinite(widths)) or np.any(widths <= 0):
        raise ValueError("window_width values must be finite and positive")

    distance = np.abs(bark_centers[:, np.newaxis] - bark_frequencies[np.newaxis, :])
    scaled_distance = distance / widths[:, np.newaxis]
    if window == "triangular":
        matrix = np.maximum(1.0 - scaled_distance, 0.0)
    elif window in {"hann", "hamming"}:
        if window == "hann":
            matrix = 0.5 + 0.5 * np.cos(np.pi * scaled_distance)
        else:
            matrix = 0.54 + 0.46 * np.cos(np.pi * scaled_distance)
        matrix[scaled_distance > 1] = 0.0
    else:
        matrix = np.exp(-0.5 * scaled_distance**2)

    column_sums = matrix.sum(axis=0)
    uncovered = column_sums == 0
    nearest_centers = np.abs(
        bark_centers[:, np.newaxis] - bark_frequencies[np.newaxis, :]
    ).argmin(axis=0)
    matrix[nearest_centers[uncovered], np.flatnonzero(uncovered)] = 1.0
    matrix /= matrix.sum(axis=0, keepdims=True)
    return matrix

def spectrum_to_bark(freqs, levels, bark_step = 1, window = None):
    barks_bins = bark(np.array(freqs), method="wang")
    bark_levels = frequency_to_bark_matrix(freqs, bark_centers=None, bark_step=bark_step, window = window) @ levels 
    return barks_bins, bark_levels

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
