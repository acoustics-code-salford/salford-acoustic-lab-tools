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


class OuterEarFilter:
    """Outer ear filter based on ECMA418-2 2025"""

    def __init__(self):
        self.coeffs = {
            1: {"b": [1.015896, -1.925299, 0.922188], "a": [1, -1.925299, 0.938014]},
            2: {"b": [0.958943, -1.806088, 0.876439], "a": [1, -1.806088, 0.835382]},
            3: {"b": [0.961372, -1.763632, 0.821788], "a": [1, -1.763632, 0.783160]},
            4: {"b": [2.225804, -1.434650, -0.498204], "a": [1, -1.434650, 0.727599]},
            5: {"b": [0.471735, -0.366092, 0.244145], "a": [1, -0.366092, -0.284120]},
            6: {"b": [0.115267, 0.000000, -0.115267], "a": [1, -1.796003, 0.805838]},
            7: {"b": [0.988029, -1.912434, 0.926132], "a": [1, -1.912434, 0.914161]},
            8: {"b": [1.952238, 0.162320, -0.667994], "a": [1, 0.162320, 0.284244]},
        }

    def filter(self, x, soundfield="direct"):
        if soundfield == "direct":
            start = 0
        elif soundfield == "diffuse":
            start = 2
        else:
            raise ValueError(f"soundfield {soundfield} is not supported")
        for k in list(self.coeffs.values())[start:]:

            x = sosfilt(np.concatenate([k["b"], k["a"]]), x)

        return x


def C_weighting(sig, fs):
    # TODO!
    return None
