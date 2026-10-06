import numpy as np
from scipy.signal import butter, sosfilt, sosfreqz

from ..feature_extraction import critical_bands as cb
from .weightings import A_WEIGHTING, C_WEIGHTING, DOG_WEIGHTING


class ThirdOctaveFilterbank:
    def __init__(self, fs):

        self.freqs = list(A_WEIGHTING.keys())
        self.levels = 1
        self.filterbank = [
            butter(1, self.calculate_bands(f, fs), btype="band", output="sos")
            for f in self.freqs
        ]

    def calculate_bands(self, fc, fs):
        fd = 10**0.05
        f_upper = fc * fd
        f_lower = fc / fd
        return f_lower / fs * 2, f_upper / fs * 2

    def filter(self, x):
        return np.array([sosfilt(b, x) for b in self.filterbank])        

    def __call__(self, x):
        return self.filter(x)

class WeightingFilter:
    def __init__(self):
        pass

    def calculate_bands(self, fc, fs):
        fd = 10**0.05
        f_upper = fc * fd
        f_lower = fc / fd
        return 2 * f_lower / fs, 2 * f_upper / fs

    def filter(self, x):
        return np.sum([sosfilt(b, x) * g for b, g in zip(self.filterbank, self.levels)], axis = 0) * self.normalization
        

    def __call__(self, x):
        return self.filter(x)
    
class CriticalBandFilter(WeightingFilter):
    def __init__(self, fs, min_bark = 1, max_bark = 25, bark_width = 1):
        self.barks = np.arange(min_bark+ bark_width/2, max_bark+ bark_width/2, bark_width)
        self.frequencies = cb.inverse_bark(self.barks)
        #self.lower_frequencies, self.bandwidths, self.upper_frequencies = np.array([cb.critical_band(f) for f in self.frequencies]).T
        self.lower_frequencies = cb.inverse_bark(self.barks - bark_width)
        self.upper_frequencies = cb.inverse_bark(self.barks + bark_width)
        
        self.filterbank = [
            butter(1, (l/fs*2, u/ fs * 2), btype="band", output="sos")
            for l, u in zip(self.lower_frequencies, self.upper_frequencies)
        ]
        self.levels = np.ones(self.frequencies.shape)

    def calculate_bands(self, min_bark, max_bark):
        raise(f"band calculation is not implemented as a member function for {self}")
    
    def filter(self, x):
        return np.array([sosfilt(b, x) * g for b, g in zip(self.filterbank, self.levels)])
        

class AWeighting(WeightingFilter):
    def __init__(self, fs, reference_frequency = 1000):
        self.freqs = list(A_WEIGHTING.keys())
        self.levels = 10 ** (np.array(list(A_WEIGHTING.values())) / 20)
        self.filterbank = [
            butter(1, self.calculate_bands(f, fs), btype="band", output="sos")
            for f in self.freqs
        ]
        responses = np.array([
            sosfreqz(filter_, worN=[reference_frequency], fs=fs)[1][0]
            for filter_ in self.filterbank
        ])

        combined_response = np.sum(responses * self.levels)
        self.normalization = 1 / abs(combined_response)
        #self.Super().__init__()
    
    
class CWeighting(WeightingFilter):
    def __init__(self, fs):
        self.freqs = list(C_WEIGHTING.keys())
        self.levels = 10 ** (np.array(list(C_WEIGHTING.values())) / 20)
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


class AuditoryFilter:
    """Auditory filter based on ECMA418-2 2025"""

    def __init__(self):
        self.fs = 48000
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
    def frequency_response(self, soundfield="direct", points=4096):
        if soundfield == "direct":
            start = 0
        elif soundfield == "diffuse":
            start = 2
        else:
            raise ValueError(f"soundfield {soundfield} is not supported")

        frequencies = np.linspace(0, self.fs / 2, points)
        sections = np.array([
            k["b"] + k["a"]
            for k in list(self.coeffs.values())[start:]
        ])

        return sosfreqz(sections, worN=frequencies, fs=self.fs)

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


class ThirdOctaveAuditoryFilter(WeightingFilter):
    def __init__(self, fs=48000, reference_frequency = 1000):
        self.freqs = list(A_WEIGHTING.keys())
        f, z = AuditoryFilter().frequency_response(points = 24000)
        self.levels = [np.abs(z[f.astype(int) == int(k)]).item() for k in A_WEIGHTING.keys()]
        self.filterbank = [
            butter(1, self.calculate_bands(f, fs), btype="band", output="sos")
            for f in self.freqs
        ]
        responses = np.array([
            sosfreqz(filter_, worN=[reference_frequency], fs=fs)[1][0]
            for filter_ in self.filterbank
        ])

        combined_response = np.sum(responses * self.levels)
        self.normalization = 1 / abs(combined_response)

def C_weighting(sig, fs):
    # TODO!
    return None
