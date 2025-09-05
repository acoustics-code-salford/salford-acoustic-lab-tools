import numpy as np
from scipy.signal import butter, sosfilt

from .weightings import A_WEIGHTING, C_WEIGHTING, DOG_WEIGHTING


class WeightingFilter:
    def __init__(self):
        pass

    def calculate_bands(self, fc, fs):
        fd = 10**0.05
        f_upper = fc * fd
        f_lower = fc / fd
        return f_lower / fs * 2, f_upper / fs * 2

    def filter(self, x):
        return np.sum(
            [sosfilt(b, x) * g for b, g in zip(self.filterbank, self.levels)], axis=0
        )


class AWeighting(WeightingFilter):
    def __init__(self, fs):
        self.freqs = list(A_WEIGHTING.keys())
        self.levels = 10 ** (np.array(list(A_WEIGHTING.values())) / 20)
        self.levels /= self.levels.max()
        self.filterbank = [
            butter(1, self.calculate_bands(f, fs), btype="band", output="sos")
            for f in self.freqs
        ]
        self.Super().__init__()


class CWeighting(WeightingFilter):
    def __init__(self, fs):
        self.freqs = list(C_WEIGHTING.keys())
        self.levels = 10 ** (np.array(list(C_WEIGHTING.values())) / 20)
        self.levels /= self.levels.max()
        self.filterbank = [
            butter(1, self.calculate_bands(f, fs), btype="band", output="sos")
            for f in self.freqs
        ]
        self.Super().__init__()


class DogWeighting(WeightingFilter):
    def __init__(self, fs):
        self.freqs = list(DOG_WEIGHTING.keys())
        self.levels = 10 ** (np.array(list(DOG_WEIGHTING.values())) / 20)
        self.levels /= self.levels.max()
        self.filterbank = [
            butter(1, self.calculate_bands(f, fs), btype="band", output="sos")
            for f in self.freqs
        ]
        self.Super().__init__()


def C_weighting(sig, fs):
    # TODO!
    return None
