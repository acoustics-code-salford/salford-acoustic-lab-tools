from salford_acoustic_lab_tools.experimental.hearing_aids import iso60118_15


def test_load_audio_from_package_resources():
    sample_rate, data = iso60118_15.load_audio("Calibration_Tone_10s_16bit.wav")

    assert sample_rate > 0
    assert data.size > 0
