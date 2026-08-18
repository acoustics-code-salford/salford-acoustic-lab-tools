import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import convolve

FREQ_RESOLUTION = 128


def fft_delay(d, fs=16000, time=5):
    """Creates a frequency domain impulse response representing a unity gain fractional delay

    Args:
        d (float): delay
        fs (int): samplerate
        time (int, optional): IR length in seconds


    Returns:
        _type_: _description_
    """
    t = np.linspace(0, 2 * np.pi, int(fs * time))
    h = np.fft.ifft(np.exp(-1j * (t * d * fs))).real
    return h / np.abs(h).max()


def complex_lambda(
    λ, ηλ, ω=None, ω0=2 * np.pi
):
    if ω is None:
        ω = np.linspace(0, 2 * np.pi, FREQ_RESOLUTION)
    return λ - (1j * ηλ) * (ω / ω0)


def complex_mu(
    μ, ημ, ω=None, ω0=2 * np.pi
):
    if ω is None:
        ω = np.linspace(0, 2 * np.pi, FREQ_RESOLUTION)
    return μ - (1j * ημ) * (ω / ω0)


def longitudinal_wave_speed(λ, μ, ρ):
    return np.sqrt((λ + 2 * μ) / ρ)


def shear_wave_speed(μ, ρ):
    return np.sqrt(μ / ρ)


def complex_bulk_modulus(λ, μ):
    return λ + 2 * μ / 3


def longitudinal_wave_speed_scaled(λ, μ, ρ):
    return np.sqrt((λ + 2.0 * μ) / ρ) * 1000


def complex_longitudinal_wave_speed(
    λ, μ, ηλ, ημ, ρ, ω=None, ω0=2 * np.pi
):
    if ω is None:
        ω = np.linspace(0, 2 * np.pi, FREQ_RESOLUTION)
    return np.sqrt(complex_lambda(λ, ηλ, ω, ω0) + 2 * complex_mu(μ, ημ, ω, ω0) / ρ)


def shear_wave_speed_scaled(μ, ρ):
    return np.sqrt(μ / ρ) * 1000


def complex_shear_wave_speed(
    μ, ημ, ρ, ω=None, ω0=2 * np.pi
):
    if ω is None:
        ω = np.linspace(0, 2 * np.pi, FREQ_RESOLUTION)
    return np.sqrt(complex_mu(μ, ημ, ω, ω0) / ρ)


def biot_coefficient(d, η, depth, z=None):
    if z is None:
        z = np.sqrt(3)
    viscosity_loss = η / ((0.5 * depth) ** 2)
    z_coeff = z**2 / (1 - (1 / z) * np.tanh(z))
    return 1 / (1 + (viscosity_loss * z_coeff) * d)


def uniform(lower_limit, upper_limit):
    return np.random.rand() * (upper_limit - lower_limit) + lower_limit


def lame_first(E, v):
    return (E * v) / ((1 + v) * (1 - 2 * v))


def lame_second(E, v):
    return E / (2 * (1 + v))


class ElasticMaterial:
    def __init__(self, E, v, ηλ, ημ, ρ, a):
        self.E = E
        self.v = v
        self.λ = lame_first(E, v)
        self.ηλ = ηλ
        self.μ = lame_second(E, v)
        self.ημ = ημ
        self.ρ = ρ
        self.complex_λ = complex_lambda(self.λ, self.ηλ)
        self.complex_μ = complex_mu(self.μ, self.ημ)
        self.c_l = longitudinal_wave_speed(self.λ, self.μ, ρ)
        self.c_s = shear_wave_speed(self.μ, ρ)
        self.intrinsic_damping = a
        self.complex_c_l = complex_longitudinal_wave_speed(
            self.complex_λ, self.ηλ, self.complex_μ, self.ημ, ρ
        )
        self.complex_c_s = complex_shear_wave_speed(self.complex_μ, self.ημ, ρ)

        self.complex_k_l = np.linspace(0, 2 * np.pi, FREQ_RESOLUTION) / self.c_l
        self.complex_k_s = np.linspace(0, 2 * np.pi, FREQ_RESOLUTION) / self.c_s

    def to_device(self, device):
        # NumPy arrays do not have device management like PyTorch
        # This method is kept for API compatibility but is a no-op
        return self

    def cuda(self):
        # Not applicable for NumPy - kept for API compatibility
        return self

    def cpu(self):
        # Not applicable for NumPy - kept for API compatibility
        return self


# material properties from structx.com
class Sand(ElasticMaterial):
    def __init__(self):
        self.E_range = (5.0e6, 81.0e6)
        self.ηλ_range = (0.01, 0.5)
        self.v_range = (0.15, 0.4)
        self.ημ_range = (0.01, 0.5)
        self.ρ_range = (2, 2.5)
        self.k_range = (1.6e3, 1.8e3)
        self.intrinsic_damping_range = (1.255e-3, 0.5)
        super().__init__(
            uniform(*self.E_range),
            uniform(*self.v_range),
            uniform(*self.ηλ_range),
            uniform(*self.ημ_range),
            uniform(*self.ρ_range),
            uniform(*self.intrinsic_damping_range),
        )


class Silt(ElasticMaterial):
    def __init__(self):
        self.E_range = (7.0e6, 21.0e6)
        self.ηλ_range = (0.02, 0.08)
        self.v_range = (0.3, 0.35)
        self.ημ_range = (0.02, 0.08)
        self.ρ_range = (2, 2.5)
        self.k_range = (1.6e3, 1.8e3)
        self.intrinsic_damping_range = (1.255e-3, 0.3)
        super().__init__(
            uniform(*self.E_range),
            uniform(*self.v_range),
            uniform(*self.ηλ_range),
            uniform(*self.ημ_range),
            uniform(*self.ρ_range),
            uniform(*self.intrinsic_damping_range),
        )


class Clay(ElasticMaterial):
    def __init__(self):
        self.E_range = (1e6, 250e6)
        self.ηλ_range = (0.03, 0.25)
        self.v_range = (0.1, 0.5)
        self.ημ_range = (0.08, 0.25)
        self.ρ_range = (2e2, 2.5e3)
        self.k_range = (1.6e3, 1.8e3)
        self.intrinsic_damping_range = (1.255e-3, 0.1)
        super().__init__(
            uniform(*self.E_range),
            uniform(*self.v_range),
            uniform(*self.ηλ_range),
            uniform(*self.ημ_range),
            uniform(*self.ρ_range),
            uniform(*self.intrinsic_damping_range),
        )


materials = {
    "sand": Sand,
    "silt": Silt,
    "clay": Clay,
}


def total_distance(distance, order, depth=1.0):
    if order > 0:
        distance = np.sqrt(
            (distance / (order + 1)) ** 2 + depth**2
        ) * (order + 1)

    return distance


def longitudinal_path_delay(material, order, distance, depth=1.0):
    return total_distance(distance, order, depth) / material.c_l


def shear_path_delay(material, order, distance, depth=1):
    return total_distance(distance, order, depth) / material.c_s


def path_angle_correction(order, distance, depth=1):
    if not order == 0:
        return np.cos(np.arctan((distance / order) / depth))
    return 0


def shear_path_loss(material, order, distance, depth=1):
    return biot_coefficient(
        total_distance(distance, order, depth),
        material.ηλ,
        depth,
    )


def characteristic_impedance(ρ, c, S):
    return (ρ * c) / S


def particle_velocity(pressure, ρ, c):
    return pressure / (np.dot(np.array([ρ * c]), np.array([c])))


def transfer_matrix_loss_longitudinal(signal, material, f, distance, depth=1):
    z = characteristic_impedance(material.ρ, material.c_l, depth)
    distance = float(distance)
    T = np.array(
        [
            [
                np.cos(distance),
                1j * z * np.sin(distance),
            ],
            [1j / z * np.sin(distance), np.cos(distance)],
        ]
    )
    return np.matmul(
        T,
        np.array(
            [signal, particle_velocity(signal, material.ρ, material.c_l)],
            dtype=np.complex64,
        ),
    )


def sinc_delay(d, fs, t, w=1):
    w = 2 * np.pi * w
    d = d * fs
    return np.sin(w * (t - d)) / (w * (t - d) + 2e-16)


def calculated_damping(λ, ηλ, μ, ημ):
    return (λ * ηλ + 2 * μ * ημ) / (2 * (λ + 2 * μ))


def damping(material, order, d, depth, wavetype="longitudinal"):
    d = float(d)
    if not ((not wavetype == "longitudinal") ^ (not wavetype == "shear")):
        raise ValueError("wavetype not supported")
    n = 1.0
    if order == 0:
        if wavetype == "longitudinal":
            n = 2.0
        if wavetype == "shear":
            n = 0.5
    td = total_distance(d, order, depth)
    if isinstance(td, np.ndarray):
        td = float(td)
    intrinsic_damping_val = float(material.intrinsic_damping) if isinstance(material.intrinsic_damping, np.ndarray) else material.intrinsic_damping
    w = ((1 / td) ** n) * np.exp(
        -(intrinsic_damping_val) * (td - 1)
    )

    return w


def generate_impulse_response(
    material,
    distance,
    depth=1.0,
    num_paths=100,
    sample_rate=16000,
    ir_len=5,
    impulse_width=10,
):
    decay = np.exp(-np.linspace(0, ir_len, int(sample_rate * ir_len)) / (ir_len / 5) / (1-material.intrinsic_damping))
    resonance_g = 0# 1.1 * np.cos(np.linspace(0, 2 * np.pi * ir_len, int(sample_rate * ir_len)) * (188)) * decay
    resonance_l = resonance_g+(np.cos(np.linspace(0, 2 * np.pi * ir_len, int(sample_rate * ir_len)) * (material.c_l/depth)) * decay) 
    resonance_s = resonance_g+(np.cos(np.linspace(0, 2 * np.pi * ir_len, int(sample_rate * ir_len)) * (material.c_s/depth)) * decay) 
    d_l = [
        longitudinal_path_delay(material, i, distance, depth)
        for i in range(num_paths)
        if (i % 2 == 1 or i == 0)
    ]
    th_l = [
        path_angle_correction(i, distance, depth)
        * damping(material, i, distance, depth, "longitudinal")
        for i in range(num_paths)
        if (i % 2 == 1 or i == 0)
    ]
    d_s = [
        shear_path_delay(material, i, distance, depth)
        for i in range(num_paths)
        if (i % 2 == 1 or i == 0)
    ]
    th_s = [
        (1 - path_angle_correction(i, distance, depth))
        * damping(material, i, distance, depth, "shear")
        for i in range(num_paths)
        if (i % 2 == 1 or i == 0)
    ]
    # t = np.linspace(0, ir_len, int(sample_rate * (ir_len / 1000)))
    ir = np.zeros(int(sample_rate * ir_len))

    for dl, thl, ds, ths in zip(d_l, th_l, d_s, th_s):
        l = fft_delay(dl, fs=sample_rate, time=ir_len) * thl
        s = fft_delay(ds, fs=sample_rate, time=ir_len) * ths
        ir += convolve(l, resonance_l, mode="full")[: len(ir)]
        ir += convolve(s, resonance_s, mode="full")[: len(ir)]
    return ir


if __name__ == "__main__":
    sand = Sand()
    material = sand
    distance = 50
    depth = 2
    fs = 16000
    winlength = 250
    n_paths = 200
    fw = 10
    # adjust for cosine of incidence on receiver

    d_l = [
        longitudinal_path_delay(sand, i, distance, depth)
        for i in range(n_paths)
        if (i % 2 == 1 or i == 0)
    ]
    th_l = [
        path_angle_correction(i, distance, depth)
        * damping(material, i, distance, depth, "longitudinal")
        for i in range(n_paths)
        if (i % 2 == 1 or i == 0)
    ]
    d_s = [
        shear_path_delay(sand, i, distance, depth)
        for i in range(n_paths)
        if (i % 2 == 1 or i == 0)
    ]
    th_s = [
        (1 - path_angle_correction(i, distance, depth))
        * damping(material, i, distance, depth, "shear")
        for i in range(n_paths)
        if (i % 2 == 1 or i == 0)
    ]
    t = np.linspace(0, winlength, fs // 2)
    ir = np.zeros([fs // 2])
    plot_IRs = True
    if plot_IRs:
        f, a = plt.subplots(3, 1)

        for m, ax in zip(materials.values(), a):
            m_ = m()
            for d in [250]:
                x = generate_impulse_response(
                    m_, d, depth=1, num_paths=10000, sample_rate=250, ir_len=1
                )
                ax.plot(x)
            # ax.set_ylim([-1, 1])
        # for ax in a:
        #    ax.set_xlim(30, 50)
        plt.show()

    plot_damping = False
    if plot_damping:
        f, a = plt.subplots(2, 1)
        x_l = [
            [damping(sand, o, d, 1) for d in np.linspace(1, 250, 250)]
            for o in np.arange(0, 10)
        ]
        x_s = [
            [
                damping(sand, o, d, 1, wavetype="shear")
                for d in np.linspace(1, 250, 250)
            ]
            for o in np.arange(0, 10)
        ]
        for xa, xb, o in zip(x_l, x_s, np.arange(0, 10)):
            a[0].plot(np.linspace(1, 250, 250), xa, label=f"{o}th order")
            a[1].plot(np.linspace(1, 250, 250), xb, label=f"{o}th order")
        for ax in a:
            ax.set_ylabel("Damping coefficient")
        a[0].set_title("longitudinal waves")
        a[1].set_title("shear waves waves")
        a[1].set_xlabel("Distance (m)")
        a[0].legend()
        plt.show()
