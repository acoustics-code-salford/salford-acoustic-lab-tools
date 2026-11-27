import numpy as np

from salford_acoustic_lab_tools.experimental.spherical_harmonics.sh import (
    P,
    Y,
    normalisation,
    real_sh,
)


def test_normalisation_uses_orthonormal_spherical_harmonic_scale():
    assert np.isclose(normalisation(0, 0), 1 / np.sqrt(4 * np.pi))
    assert np.isclose(normalisation(1, 0), np.sqrt(3 / (4 * np.pi)))
    assert np.isclose(normalisation(1, 1), np.sqrt(3 / (4 * np.pi)))


def test_p_returns_associated_legendre_with_spherical_normalisation():
    theta = np.array([0.0, np.pi / 2, np.pi])
    x = np.cos(theta)
    actual = P(theta, 1, 1)
    expected = np.sqrt(3 / (4 * np.pi)) * (-np.sqrt(1 - x**2))
    assert np.allclose(actual, expected)


def test_real_harmonic_sign_and_axes():
    theta = np.pi / 2
    phi = 0.0
    assert np.isclose(Y(theta, phi, 0, 0), 1 / np.sqrt(4 * np.pi))
    assert np.isclose(Y(theta, phi, 1, 0), 0.0)
    assert np.isclose(Y(theta, phi, 1, 1), -np.sqrt(3 / (4 * np.pi)))
    assert np.isclose(Y(theta, np.pi / 2, 1, -1), -np.sqrt(3 / (4 * np.pi)))


def test_real_sh_accepts_order_vector_and_returns_one_column_per_order():
    theta = np.array([0.2, 0.7, 1.1])
    phi = 0.4
    orders = [-1, 0, 1]

    actual = real_sh(theta, phi, 1, orders)
    expected = np.column_stack([Y(theta, phi, 1, m) for m in orders])

    assert actual.shape == (theta.size, len(orders))
    assert np.allclose(actual, expected)


def test_invalid_degree_and_order():
    try:
        P(np.array([0.0]), 1, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("P must reject |m| > l")
