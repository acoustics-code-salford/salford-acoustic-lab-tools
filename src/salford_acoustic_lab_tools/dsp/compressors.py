import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import fftconvolve


class Compressor:
    def __init__(self, fs, attack, decay, threshold, ratio, detector = "rms"):
        self.fs = fs
        self.attack = attack
        self.decay = decay
        self.threshold = threshold
        self.ratio = ratio  # Convert dB to linear
        self.detector = detector
        
        if self.detector == "rms":
            self.detector_kernel = np.ones(int(self.fs * 0.125)) / (int(self.fs * 0.125))
        elif self.detector == "linear" or self.detector == "exponential":
            self.detector_kernel = self.create_kernel()
        self.envelope = None
        self.detector_envelope = None

    def exponential_curve(self, samples, direction = "up"):
        curve = np.exp(-np.linspace(0, 1, samples) * np.e)
        if direction == "down":
            return curve
        elif direction == "up":
            return np.flip(curve)

    def create_kernel(self):
        attack_samples = int(self.attack * self.fs)
        decay_samples = int(self.decay * self.fs)
        if self.detector == "linear":
            kernel = np.concatenate(
                [
                    np.linspace(1, 0, attack_samples),
                    np.linspace(1, 0, decay_samples)
                ]
            )
        elif self.detector == "exponential":
            kernel = np.concatenate(
                [
                    self.exponential_curve(attack_samples, direction="down"),
                    self.exponential_curve(decay_samples, direction="down")
                ]
            )
        
        return kernel / np.sum(kernel)  # Normalize the kernel

    def slew(self, gain):
        plt.plot(gain)
        for i in range(1, len(gain)):
            if gain[i] < gain[i - 1]:
                gain[i] = gain[i - 1] + (gain[i] - (gain[i - 1])) * 1/(self.fs * self.attack)
            else:
                gain[i] = gain[i - 1] + (gain[i] - (gain[i - 1])) * 1/(self.fs * self.decay)
        plt.plot(gain)
        plt.show()
        return gain
    

    def process(self, x):
        self.detector_envelope = fftconvolve(np.abs(x), self.detector_kernel, mode="same")
        self.gain = np.ones_like(x)
        self.gain[self.detector_envelope > 10 ** (self.threshold / 20)] = 1 / self.ratio
        self.gain = self.slew(self.gain)
        x = x * self.gain
        return x
    
    def __call__(self, x):
        return self.process(x)