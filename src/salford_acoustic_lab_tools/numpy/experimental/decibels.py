from dataclasses import dataclass, field

import numpy as np


@dataclass()
class dB:
    def __init__(self, x, reference=2e-5, dBtype="amplitude"):
        if type(x) == list:
            x = np.array(x)
        self.type = dBtype
        if dBtype not in ["amplitude", "power"]:
            raise ValueError("dBtype must be 'amplitude' or 'power'")
        if dBtype == "power":
            self.scalar = 10
        elif dBtype == "amplitude":
            self.scalar = 20
        self.value = self.scalar * np.log10(np.abs(x) / reference)
        self.linear = x
        self.reference = reference

    def __call__(self):
        return self.value

    def __add__(self, other):
        if isinstance(other, dB):
            if other.type != self.type:
                raise ValueError("Cannot add dB values of different types")
            return dB(
                (10 ** (self.value / self.scalar) + 10 ** (other.value / self.scalar))
                * self.reference,
                self.reference,
            )
        else:
            combined_linear = self.linear + (
                10 ** (other / self.scalar) * self.reference
            )
            return dB(combined_linear, self.reference, self.type)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, dB):
            return dB(
                (10 ** (0.05 * self.value) - 10 ** (0.05 * other.value))
                * self.reference,
                self.reference,
                self.type,
            )
        else:
            combined_linear = self.linear - (
                10 ** (other / self.scalar) * self.reference
            )
            return dB(combined_linear, self.reference, self.type)

    def __rsub__(self, other):
        if isinstance(other, dB):
            return other.__sub__(self)
        else:
            combined_linear = (
                10 ** (other / self.scalar) * self.reference
            ) - self.linear
            return dB(combined_linear, self.reference)

    def __mul__(self, other):
        if isinstance(other, dB):
            raise ValueError("Cannot multiply two dB values")
        else:
            combined_linear = self.linear * other
            return dB(combined_linear, self.reference)

    def __repr__(self):
        if type(self.value) == np.ndarray:
            return "".join([f"{v:.2f}dB " for v in self.value])
        return f"{self.value:.2f}dB"

    def to_linear(self):
        return self.linear

    def __eq__(self, other):
        if isinstance(other, dB):
            return self.value == other.value and self.type == other.type
        else:
            return self.value == other

    def __array__(self):
        return np.array(self.value)

    def sum(self):
        return dB(np.sum(self.linear), self.reference, self.type)

    def mean(self):
        return dB(np.mean(self.linear), self.reference, self.type)


if __name__ == "__main__":
    a = dB(0.5)
    b = dB(0.5)
    c = a + b
    v = 65.0
    t = 2
    print("Testing dB class")
    print(a(), "+", b(), "=", c)
    print(c(), "+", v, " = ", (c + v))
    print(c(), "-", v, " = ", (c - v))
    print(c(), "*", t, " = ", (c * t))
    print("Testing vector behaviour")
    signal = (
        np.random.normal(0, 0.2, 1000)
        + np.sin(np.linspace(0, 100 * np.pi * 2, 1000)) * 0.707
    )
    k = dB(np.abs(np.fft.rfft(signal)) / len(signal) * 2, reference=1)
    print(k.sum(), k.mean(), (k * 2).sum(), (k * 3).mean())
