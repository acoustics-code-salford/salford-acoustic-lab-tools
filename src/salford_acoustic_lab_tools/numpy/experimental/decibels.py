from dataclasses import dataclass, field

import numpy as np


@dataclass()
class dB:
    def __init__(self, x, reference=2e-5):
        self.value = 20 * np.log10(np.abs(x) / reference)
        self.linear = x
        self.reference = reference

    def __call__(self):
        return self.value

    def __add__(self, other):
        if isinstance(other, dB):
            return dB(
                (10 ** (0.05 * self.value) + 10 ** (0.05 * other.value))
                * self.reference,
                self.reference,
            )
        else:
            combined_linear = self.linear + (10 ** (other * 0.05) * self.reference)
            return dB(combined_linear, self.reference)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, dB):
            return dB(
                (10 ** (0.05 * self.value) - 10 ** (0.05 * other.value))
                * self.reference,
                self.reference,
            )
        else:
            combined_linear = self.linear - (10 ** (other * 0.05) * self.reference)
            return dB(combined_linear, self.reference)

    def __rsub__(self, other):
        if isinstance(other, dB):
            return other.__sub__(self)
        else:
            combined_linear = (10 ** (other * 0.05) * self.reference) - self.linear
            return dB(combined_linear, self.reference)

    def __mul__(self, other):
        if isinstance(other, dB):
            raise ValueError("Cannot multiply two dB values")
        else:
            combined_linear = self.linear * other
            return dB(combined_linear, self.reference)

    def __repr__(self):
        return f"{self.value:.2f}dB"

    def to_linear(self):
        return self.linear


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
    print("Testing vector arithmatic")
    k = np.array([a, b])
    print((k * t), (k + c))
