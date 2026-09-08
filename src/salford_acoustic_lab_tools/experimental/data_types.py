from dataclasses import dataclass, field
from itertools import product

import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import windows

reference_levels = {
    "dBSPL": 2e-5,
    "dBspl": 2e-5,
    "dBW": 10e-12,
    "dBw": 10e-12,
    "dBu": 0.775,
    "dBV": 1.0,
    "dBv": 1.0,
    "dBFS": 1.0,
}


@dataclass()
class Interval:
    lower_bound: float = field(default=0.0)
    upper_bound: float = field(default=1.0)

    def __init__(self, lower_bound, upper_bound, dtype="real"):
        self.dtype = dtype
        if type(lower_bound) == list:
            lower_bound = np.array(lower_bound)
        if type(upper_bound) == list:
            upper_bound = np.array(upper_bound)
        if type(lower_bound) == "complex" or type(upper_bound) == type(1 + 1j):
            self.dtype = "complex"
        if type(lower_bound) == np.ndarray and type(upper_bound) == np.ndarray:
            if lower_bound.shape != upper_bound.shape:
                raise ValueError("Lower and upper bounds must have the same shape")
            if lower_bound.dtype in [
                np.complex64,
                np.complex128,
            ] or upper_bound.dtype in [np.complex64, np.complex128]:
                self.dtype = "complex"
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.width = self.upper_bound - self.lower_bound
        self.center = (self.lower_bound + self.upper_bound) / 2

    def __post_init__(self):
        if self.lower_bound >= self.upper_bound:
            raise ValueError("Interval start must be less than end")

    def __contains__(self, item):
        return self.lower_bound <= item <= self.upper_bound

    def __repr__(self):
        return f"[{self.lower_bound}, {self.upper_bound}]"

    def __add__(self, other):
        if isinstance(other, Interval):
            if self.dtype != other.dtype:
                raise ValueError("Cannot add Intervals of different data types")
            if self.dtype == "real":
                return Interval(
                    self.lower_bound + other.lower_bound,
                    self.upper_bound + other.upper_bound,
                )
            elif self.dtype == "complex":
                return Interval(
                    (self.lower_bound.real + other.lower_bound.real)
                    + 1j * (self.lower_bound.imag + other.lower_bound.imag),
                    (self.upper_bound.real + other.upper_bound.real)
                    + 1j * (self.upper_bound.imag + other.upper_bound.imag),
                )
        else:
            raise ValueError("Can only add Interval to Interval")

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, Interval):
            if self.dtype != other.dtype:
                raise ValueError("Cannot add Intervals of different data types")
            if self.dtype == "real":
                return Interval(
                    self.lower_bound - other.upper_bound,
                    self.upper_bound - other.lower_bound,
                )
            elif self.dtype == "complex":
                return Interval(
                    (self.lower_bound.real - other.upper_bound.real)
                    + 1j * (self.lower_bound.imag + other.upper_bound.imag),
                    (self.upper_bound.real + other.lower_bound.real)
                    + 1j * (self.upper_bound.imag + other.lower_bound.imag),
                )
        else:
            raise ValueError("Can only subtract Interval from Interval")

    def __rsub__(self, other):
        if isinstance(other, Interval):
            return other.__sub__(self)
        else:
            raise ValueError("Can only subtract Interval from Interval")

    def __mul__(self, other):
        if isinstance(other, Interval):
            if self.dtype != other.dtype:
                raise ValueError("Cannot add Intervals of different data types")
            if self.dtype == "real":
                combinations = [
                    l * u
                    for l, u in product(
                        [self.lower_bound, self.upper_bound],
                        [other.lower_bound, other.upper_bound],
                    )
                ]
                lower = np.min(combinations, axis=0)

                upper = np.max(combinations, axis=0)
                return Interval(lower, upper)
            elif self.dtype == "complex":
                #    raise NotImplementedError("Complex interval multiplication not implemented")
                x_r = Interval(self.lower_bound.real, self.upper_bound.real)
                x_i = Interval(self.lower_bound.imag, self.upper_bound.imag)
                y_r = Interval(other.lower_bound.real, other.upper_bound.real)
                y_i = Interval(other.lower_bound.imag, other.upper_bound.imag)
                a = x_r * y_r - x_i * y_i
                b = x_r * y_i + x_i * y_r
                return Interval(
                    a.lower_bound + 1j * b.lower_bound,
                    a.upper_bound + 1j * b.upper_bound,
                )

        else:
            raise ValueError("Can only multiply Interval by Interval")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, Interval):
            if self.dtype == "real":
                if 0 in other:
                    raise ValueError("Cannot divide by an interval that includes zero")
                return self.__mul__(
                    Interval(1 / other.upper_bound, 1 / other.lower_bound)
                )
            if self.dtype == "complex":
                #    raise NotImplementedError("Complex interval division not implemented")
                x_r = Interval(self.lower_bound.real, self.upper_bound.real)
                x_i = Interval(self.lower_bound.imag, self.upper_bound.imag)
                y_r = Interval(other.lower_bound.real, other.upper_bound.real)
                y_i = Interval(other.lower_bound.imag, other.upper_bound.imag)
                denom = y_r * y_r + y_i * y_i
                a = (x_r * y_r + x_i * y_i) / denom
                b = (x_i * y_r - x_r * y_i) / denom
                return Interval(
                    a.lower_bound + 1j * b.lower_bound,
                    a.upper_bound + 1j * b.upper_bound,
                )
        else:
            raise ValueError("Can only divide Interval by Interval")

    def __eq__(self, other):
        if isinstance(other, Interval):
            return (
                self.lower_bound == other.lower_bound
                and self.upper_bound == other.upper_bound
            ) and self.dtype == other.dtype
        else:
            return False

    def __array__(self):
        return np.array([self.lower_bound, self.upper_bound])

    def __getitem__(self, index):
        return Interval(
            self.lower_bound[index], self.upper_bound[index], dtype=self.dtype
        )


@dataclass()
class dB:
    value: float = field(default=0.0)
    linear: float = field(default=1.0)
    reference: float = field(default=1)
    shape: tuple = field(default=(0,))

    def __init__(self, x, reference=2e-5, dBtype="amplitude"):
        if type(x) == list:
            x = np.array(x)
        self.type = dBtype
        self.unit = "dB"
        if dBtype in ["dBFS", "dBSPL", "dBspl", "dBV", "dBv", "dBu"]:
            self.unit = dBtype
            self.type = "amplitude"
            self.reference = reference_levels[dBtype]
        elif dBtype in ["dBw", "dBW"]:
            self.unit = dBtype
            self.type = "power"
            self.reference = reference_levels[dBtype]
        else:
            self.reference = reference
        if self.type not in ["amplitude", "power"]:
            raise ValueError("dBtype must be 'amplitude' or 'power'")
        if self.type == "power":
            self.scalar = 10
        elif self.type == "amplitude":
            self.scalar = 20
        try:
            self.value = self.scalar * np.log10(np.abs(x) / self.reference)
        except:
            self.value = self.scalar * np.log10(np.abs(x)+1e-32 / self.reference)
                    
        if type(x) == np.ndarray:
            self.shape = x.shape
        else:
            self.shape = (1,)
        self.linear = x

    def __call__(self):
        return self.value

    def __add__(self, other):
        if isinstance(other, dB):
            if other.type != self.type:
                raise ValueError("Cannot add dB values of different types")
            if self.type == "amplitude":
                combined_linear = np.sqrt(self.linear**2 + other.linear**2)
            elif self.type == "power":
                combined_linear = self.linear**2 + other.linear**2
            output = dB(
                combined_linear,
                self.reference,
                dBtype=self.type,
            )
            output.unit = self.unit
            return output
        else:
            if self.type == "amplitude":
                combined_linear = np.sqrt(
                    self.linear**2 + (10 ** (other / 20) * self.reference)
                )
            elif self.type == "power":
                combined_linear = self.linear + (10 ** (other / 10) * self.reference)
            output = dB(
                combined_linear,
                reference=self.reference,
                dBtype=self.type,
            )
            output.unit = self.unit
            return output

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return self.__add__(-other)
        # if isinstance(other, dB):
        #    return dB(
        #        (10 ** (0.05 * self.value) - 10 ** (0.05 * other.value))
        #        * self.reference,
        #        self.reference,
        #        self.type,
        #    )
        # else:
        #    combined_linear = self.linear - (
        #        10 ** (other / self.scalar) * self.reference
        #    )
        #    return dB(combined_linear, self.reference, self.type)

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

    def __matmul__(self, other):
        if isinstance(other, dB):
            if other.type != self.type:
                raise ValueError("Cannot add dB values of different types")
            if self.type == "amplitude":
                combined_linear = self.linear**2 + other.linear**2
            elif self.type == "power":
                combined_linear = self.linear**2 + other.linear**2
            output = dB(
                combined_linear,
                self.reference,
                dBtype=self.type,
            )
            output.unit = self.unit
            return output
        else:
            if self.type == "amplitude":
                combined_linear = self.linear**2 + (10 ** (other / 20) * self.reference)
            elif self.type == "power":
                combined_linear = self.linear + (10 ** (other / 10) * self.reference)
            output = dB(
                combined_linear,
                reference=self.reference,
                dBtype=self.type,
            )
            output.unit = self.unit
            return output

    def __repr__(self):
        if type(self.value) == np.ndarray:
            return "".join([f"{v:.2f}dB " for v in self.value])
        return f"{self.value:.2f}{self.unit}"

    def to_linear(self):
        return self.linear

    def __eq__(self, other):
        if isinstance(other, dB):
            return self.value == other.value and self.type == other.type
        else:
            return self.value == other

    def __array__(self):
        return np.array(self.value)

    def sum(self, axis = None):
        return dB(np.sum(self.linear, axis = axis), self.reference, self.type)

    def mean(self, axis = None):
        return dB(np.mean(self.linear, axis = axis), self.reference, self.type)

    def max(self, axis = None):
        return dB(np.max(self.linear, axis = axis), self.reference, self.type)

    def min(self, axis = None):
        return dB(np.max(self.linear, axis = axis), self.reference, self.type)

    def copy(self):
        out = dB(self.linear, reference=self.reference, dBtype=self.type)
        out.unit = self.unit
        return out

    def __neg__(self):
        out = self.copy()
        out.value = -out()
        out.linear = -out.linear
        return out

    def __pos__(self):
        out = self.copy()
        out.value = out() * np.sign(out())
        out.linear = out.linear * np.sign(out.linear)
        return out


@dataclass
class Spectrum:
    frequencies: np.ndarray = field(default_factory=lambda: np.array([]))
    values: dB = field(default_factory=lambda: dB(np.array([])))
    fs: int = field(default=44100)
    reference: float = field(default=1.0)
    dBtype: str = field(default="amplitude")

    def __init__(
        self, signal, fs=44100, reference=1.0, dBtype="amplitude", window=None
    ):
        if type(signal) == list:
            signal = np.array(signal)
        if window == None:
            window = np.ones(signal.shape)
        if type(signal) == list:
            signal = np.array(signal)

        if len(signal.shape) > 1:
            self.frequencies = np.array(
                [np.fft.rfftfreq(len(s), 1 / fs) for s in signal]
            )
        else:
            self.frequencies = np.fft.rfftfreq(len(signal), 1 / fs)
        self.fs = fs
        self.values = dB(
            np.fft.rfft(signal * window) / len(signal) * 2,
            reference=reference,
            dBtype=dBtype,
        )
        self.reference = reference
        self.dBtype = dBtype

    def to_linear(self):
        return self.values

    def __repr__(self):
        if len(self.frequencies.shape) > 1:
            return f"Spectrum with {self.frequencies.shape[1]} points from {self.frequencies[0, 0]} Hz to {self.frequencies[0, -1]} Hz"
        else:
            return f"Spectrum with {len(self.frequencies)} points from {self.frequencies[0]} Hz to {self.frequencies[-1]} Hz"

    def plot(self, ax=None, grid=True, **kwargs):
        if ax is None:
            fig, ax = plt.subplots()
        xlab = kwargs.pop("xlabel", None)
        ylab = kwargs.pop("ylabel", None)
        title = kwargs.pop("title", None)
        if title is not None:
            ax.set_title(title)
        if len(self.values().shape) >= 2:
            ax.semilogx(self.frequencies.T, self.values().T, **kwargs)
        else:
            ax.semilogx(self.frequencies, self.values(), **kwargs)
        if xlab is None:
            ax.set_xlabel("Frequency (Hz)")
        if ylab is None:
            ax.set_ylabel(f"Level ({self.values.type} dB re {self.values.reference})")
        else:
            ax.set_ylabel(kwargs.get("ylabel"))
        if grid is True:
            ax.grid(True, which="both", ls="--")
        return ax

    # TODO:
    # def impulse_response(self):
    #    mag = np.concatenate([self.values.linear, np.flip(self.values.linear)])
    #    print(mag.shape)
    #    ejw = np.exp(-1j * np.linspace(-np.pi, np.pi, mag.shape[0]))
    #    return np.fft.ifft(mag * ejw).real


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

    print("\nTesting Interval class")
    i1 = Interval(1, 2)
    i2 = Interval(3, 4)
    print("i1 =", i1)
    print("i2 =", i2)
    print("i1 + i2 =", i1 + i2)
    print("i1 - i2 =", i1 - i2)
    print("i1 * i2 =", i1 * i2)
    print("i1 / i2 =", i1 / i2)
    print("i1 == i2 ?", i1 == i2)
    print(f"dtype is {i1.dtype} and {i2.dtype}")

    i1 = Interval([1 + 1j], [2 + 8j])
    i2 = Interval(3 + 1j, 4 + 0.5j)
    print("i1 =", i1)
    print("i2 =", i2)
    print("i1 + i2 =", i1 + i2)
    print("i1 - i2 =", i1 - i2)
    print("i1 * i2 =", i1 * i2)
    print("i1 / i2 =", i1 / i2)
    print("i1 == i2 ?", i1 == i2)
    print(f"dtype is {i1.dtype} and {i2.dtype}")

    print("testing Spectrum Class")
    signal = (
        np.random.normal(0, 0.01, 44100)
        + np.sin(np.linspace(0, 2 * np.pi * 1000, 44100)) * 0.001
    )
    fig, ax = plt.subplots(2, 1)
    spectrum = Spectrum(signal)
    spectrum.plot(ax=ax[0])
    dual_spectrum = Spectrum([signal, signal * 0.2])
    dual_spectrum.plot(ax=ax[1], label=["original", f"{dB(.2, reference=1)} lower"])
    plt.legend()

    print(spectrum)
    print(dual_spectrum)
    plt.show()
