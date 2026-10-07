import numpy as np
from scipy.signal import butter, filtfilt, sosfilt, sosfreqz

from ..weighting_filters.weighting_filters_functions import *


class Filter:
    def __init__(self, cutoff_freqs, fs, filter_type = "lowpass", order=4, zero_phase=False):
        self.fs = fs
        self.filter_type = filter_type
        self.cutoff_freqs = cutoff_freqs
        self.order = order
        self.zero_phase = zero_phase
        self.sos = self.design_filter()

    def design_filter(self):
        nyquist = 0.5 * self.fs
        normalized_cutoff = np.array(self.cutoff_freqs) / nyquist
        if self.filter_type in ['lowpass', 'highpass']:
            sos = butter(self.order, normalized_cutoff, btype=self.filter_type, output='sos')
        elif self.filter_type in ['bandpass', 'bandstop']:
            sos = butter(self.order, normalized_cutoff, btype=self.filter_type, output='sos')
        else:
            raise ValueError("Invalid filter type. Choose from 'lowpass', 'highpass', 'bandpass', or 'bandstop'.")
        return sos

    def apply_filter(self, x):
        if self.zero_phase:
            return self.apply_filter_zero_phase(x)
        else:
            return sosfilt(self.sos, x)

    def apply_filter_zero_phase(self, x):
        filtered_x = filtfilt(self.sos[:, :3], self.sos[:, 3:], x)
        return filtered_x

    def __call__(self, x):
        return self.apply_filter(x)

    def frequency_response(self, worN=4096):
        return sosfreqz(self.sos, worN=worN, fs=self.fs)

    def __add__(self, other):
        if isinstance(other, Filter):
            combined_cutoff = np.concatenate((self.cutoff_freqs, other.cutoff_freqs))
            combined_order = self.order + other.order
            return Filter(combined_cutoff, self.fs, filter_type=self.filter_type, order=combined_order, zero_phase=self.zero_phase)
        else:
            raise ValueError("Can only combine with another Filter instance.")

    def __mul__(self, other):
        if not isinstance(other, Filter):
            raise ValueError("Can only combine with another Filter instance.")

        if self.fs != other.fs:
            raise ValueError("Cannot combine filters with different sampling frequencies.")
        if self.zero_phase != other.zero_phase:
            raise ValueError("Cannot combine filters with different phase modes.")

        combined = self.__class__.__new__(self.__class__)
        combined.fs = self.fs
        combined.filter_type = "composite"
        combined.cutoff_freqs = None
        combined.order = None
        combined.zero_phase = self.zero_phase
        combined.sos = np.vstack((self.sos, other.sos))
        return combined

class LPF(Filter):
    def __init__(self, cutoff_freq, fs, order=4, zero_phase=False):
        super().__init__(cutoff_freqs=cutoff_freq, fs=fs, filter_type="lowpass", order=order, zero_phase=zero_phase)

class HPF(Filter):
    def __init__(self, cutoff_freq, fs, order=4, zero_phase=False):
        super().__init__(cutoff_freqs=cutoff_freq, fs=fs, filter_type="highpass", order=order, zero_phase=zero_phase)   

class BPF(Filter):
    def __init__(self, cutoff_freqs, fs, order=4, zero_phase=False):
        super().__init__(cutoff_freqs=cutoff_freqs, fs=fs, filter_type="bandpass", order=order, zero_phase=zero_phase)

class LowShelf(Filter):
    def __init__(self, cutoff_freq, fs, gain_db, order=4, zero_phase=False):
        self.gain_db = gain_db
        super().__init__(cutoff_freqs=cutoff_freq, fs=fs, filter_type="lowpass", order=order, zero_phase=zero_phase)

    def apply_filter(self, x):
        filtered_x = super().apply_filter(x)
        gain_linear = 10 ** (self.gain_db / 20)
        return filtered_x * gain_linear + x

class HighShelf(Filter):
    def __init__(self, cutoff_freq, fs, gain_db, order=4, zero_phase=False):
        self.gain_db = gain_db
        super().__init__(cutoff_freqs=cutoff_freq, fs=fs, filter_type="highpass", order=order, zero_phase=zero_phase)

    def apply_filter(self, x):
        filtered_x = super().apply_filter(x)
        gain_linear = 10 ** (self.gain_db / 20)
        return filtered_x * gain_linear + x

class PeakFilter(Filter):
    def __init__(self, center_freq, fs, gain_db, bandwidth, order=4, zero_phase=False):
        self.center_freq = center_freq
        self.gain_db = gain_db
        self.bandwidth = bandwidth
        super().__init__(cutoff_freqs=[center_freq - bandwidth / 2, center_freq + bandwidth / 2], fs=fs, filter_type="bandpass", order=order, zero_phase=zero_phase)

    def apply_filter(self, x):
        filtered_x = super().apply_filter(x)
        gain_linear = 10 ** (self.gain_db / 20)
        return filtered_x * gain_linear + x

class NotchFilter(Filter):
    def __init__(self, center_freq, fs, bandwidth, order=4, zero_phase=False):
        self.center_freq = center_freq
        self.bandwidth = bandwidth
        super().__init__(cutoff_freqs=[center_freq - bandwidth / 2, center_freq + bandwidth / 2], fs=fs, filter_type="bandstop", order=order, zero_phase=zero_phase)   
    
    def apply_filter(self, x):
        filtered_x = super().apply_filter(x)
        return filtered_x
