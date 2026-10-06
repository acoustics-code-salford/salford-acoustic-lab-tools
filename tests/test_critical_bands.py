import numpy as np
import pytest

from salford_acoustic_lab_tools.feature_extraction.critical_bands import (
    bark,
    frequency_to_bark_matrix,
    inverse_bark,
)


def test_bark_methods_return_the_selected_formula():
    frequencies = np.array([100.0, 1000.0])

    expected_bark = 13 * np.arctan(0.00076 * frequencies) + 3.5 * np.arctan(
        (frequencies / 7500) ** 2
    )
    expected_traunmuller = (26.81 * frequencies) / (1960 + frequencies) - 0.53
    expected_wang = 6 * np.arcsinh(frequencies / 600)

    np.testing.assert_allclose(bark(frequencies), expected_bark)
    np.testing.assert_allclose(
        bark(frequencies, method="traunmuller"), expected_traunmuller
    )
    np.testing.assert_allclose(bark(frequencies, method="wang"), expected_wang)
    with pytest.raises(ValueError, match="not supported"):
        bark(frequencies, method="unknown")


def test_frequency_to_bark_matrix_spreads_energy_across_bark_bands():
    frequencies = np.geomspace(100.0, 10000.0, 6)

    matrix = frequency_to_bark_matrix(frequencies, method="wang")

    assert matrix.shape == (frequencies.size, frequencies.size)
    np.testing.assert_allclose(matrix.sum(axis=0), 1.0)
    nonzero_bands_per_bin = np.count_nonzero(matrix, axis=0)
    assert nonzero_bands_per_bin.max() > 1
    assert nonzero_bands_per_bin.max() > nonzero_bands_per_bin.min()

    input_energy = np.arange(1.0, frequencies.size + 1)
    output_energy = matrix @ input_energy
    np.testing.assert_allclose(output_energy.sum(), input_energy.sum())


def test_frequency_to_bark_matrix_supports_varying_window_widths():
    bark_centers = np.array([0.0, 1.0, 2.0, 3.0])
    frequencies = inverse_bark(np.array([0.2, 0.8, 1.4, 2.4]), method="wang")

    matrix = frequency_to_bark_matrix(
        frequencies,
        bark_centers,
        method="wang",
        window="hann",
        window_width=[0.4, 0.8, 1.2, 1.6],
    )

    assert matrix.shape == (bark_centers.size, frequencies.size)
    np.testing.assert_allclose(matrix.sum(axis=0), 1.0)
    assert not np.allclose(matrix[:, 1], matrix[:, 2])


def test_default_window_width_tracks_local_frequency_to_bark_spacing():
    source_bark = np.array([0.1, 0.2, 0.5, 1.2, 2.3, 3.5])
    frequencies = inverse_bark(source_bark, method="wang")
    bark_centers = np.linspace(source_bark.min(), source_bark.max(), 8)
    expected_widths = np.interp(
        bark_centers,
        source_bark,
        np.gradient(source_bark),
        left=np.gradient(source_bark)[0],
        right=np.gradient(source_bark)[-1],
    )

    automatic = frequency_to_bark_matrix(
        frequencies,
        bark_centers,
        method="wang",
        window="gaussian",
    )
    explicit = frequency_to_bark_matrix(
        frequencies,
        bark_centers,
        method="wang",
        window="gaussian",
        window_width=expected_widths,
    )

    np.testing.assert_allclose(automatic, explicit)