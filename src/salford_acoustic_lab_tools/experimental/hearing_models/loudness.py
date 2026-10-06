import numpy as np
from scipy.signal import resample

from ...feature_extraction import critical_bands as cb
from ...feature_extraction.spectral_features import moore_glasberg
from ...weighting_filters.weighting_filters_functions import (
    ThirdOctaveAuditoryFilter as TOAF,
)


class MooreGlasbergLoudnessTOB:
    def __init__(self, third_octave_spectrum):
        self.auditory_filter = TOAF()
        self.frequencies = np.array(list(third_octave_spectrum.keys()))
        self.spectrum = np.array(list(third_octave_spectrum.values()))
                
        self.auditory_filter_gains = np.array([l for l, f in zip(self.auditory_filter.levels, self.auditory_filter.freqs) if f in self.frequencies])
                
        self.barks, self.bark_levels = cb.spectrum_to_bark(self.frequencies, self.spectrum * self.auditory_filter_gains)

    def __call__(self):
        print(self.bark_levels)
        n_partial = moore_glasberg(self.bark_levels)
        return n_partial, np.trapezoid((n_partial), self.barks)
