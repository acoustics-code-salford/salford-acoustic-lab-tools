import numpy as np
import pytest

from salford_acoustic_lab_tools.dsp.filters import Filter


def test_multiplication_cascades_filters_and_multiplies_complex_responses():
    lowpass = Filter(1000, 48000, filter_type="lowpass")
    highpass = Filter(2000, 48000, filter_type="highpass")
    frequencies = np.array([100.0, 1000.0, 5000.0])

    cascade = lowpass * highpass

    actual_frequencies, actual_response = cascade.frequency_response(worN=frequencies)
    _, lowpass_response = lowpass.frequency_response(worN=frequencies)
    _, highpass_response = highpass.frequency_response(worN=frequencies)
    np.testing.assert_allclose(actual_frequencies, frequencies)
    np.testing.assert_allclose(
        actual_response, lowpass_response * highpass_response
    )
    assert np.iscomplexobj(actual_response)

    signal = np.sin(2 * np.pi * frequencies[2] * np.arange(256) / 48000)
    np.testing.assert_allclose(cascade(signal), highpass(lowpass(signal)))


def test_multiplication_rejects_filters_with_different_sampling_frequencies():
    first = Filter(1000, 48000)
    second = Filter(1000, 44100)

    with pytest.raises(ValueError, match="different sampling frequencies"):
        first * second


def test_multiplication_rejects_filters_with_different_phase_modes():
    first = Filter(1000, 48000)
    second = Filter(1000, 48000, zero_phase=True)

    with pytest.raises(ValueError, match="different phase modes"):
        first * second
