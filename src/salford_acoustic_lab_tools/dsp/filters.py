import numpy as np
from scipy.signal import butter, filtfilt, sosfilt

from ..weighting_filters.weighting_filters_functions import *


class Filter:
    def __init__(self, fs, filter_type, cutoff_freqs, order=4, zero_phase=False):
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

    def apply_filter(self, signal):
        if self.zero_phase:
            return self.apply_filter_zero_phase(signal)
        else:
            return sosfilt(self.sos, signal)

    def apply_filter_zero_phase(self, signal):
        filtered_signal = filtfilt(self.sos[:, :3], self.sos[:, 3:], signal)
        return filtered_signal

    def __call__(self, signal):
        return self.apply_filter(signal)
