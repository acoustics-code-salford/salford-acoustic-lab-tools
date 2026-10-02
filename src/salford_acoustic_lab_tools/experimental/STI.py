import numpy as np
from scipy import signal
from scipy.fft import fft


class STICalculator:
    """
    Compute Speech Transmission Index (STI) from an impulse response.
    Based on the guide: "A Do-it-Yourself Guide to Computing the Speech Transmission Index"
    """
    
    def __init__(self, impulse_response, sampling_rate):
        """
        Initialize the STI calculator.
        
        Args:
            impulse_response: Array of impulse response samples
            sampling_rate: Sampling rate in Hz
        """
        self.ir = np.array(impulse_response)
        self.fs = sampling_rate
        
        # Octave band center frequencies (125 Hz to 8 kHz)
        self.octave_bands = np.array([125, 250, 500, 1000, 2000, 4000, 8000])
        
        # STI weighting factors for each octave band
        self.sti_weights = np.array([0.13, 0.14, 0.11, 0.12, 0.19, 0.17, 0.14])
        
        # STI modulation frequencies (14 frequencies, 1/3 octave spaced)
        self.sti_mod_freqs = np.array([0.63, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0, 5.0, 6.3, 8.0, 10.0, 12.5])
        
        # RASTI modulation frequencies
        self.rasti_500hz_freqs = np.array([1.0, 2.0, 4.0, 8.0])
        self.rasti_2khz_freqs = np.array([0.7, 1.4, 2.8, 5.6, 11.2])
    
    def step1_square_impulse_response(self, ir):
        """Step 1: Square the impulse response to get the envelope function."""
        return ir ** 2
    
    def step2_total_energy(self, squared_ir):
        """Step 2: Integrate the squared impulse response to get total energy."""
        return np.sum(squared_ir)
    
    def step3_fft_squared_ir(self, squared_ir):
        """Step 3: Compute the Fourier transform of the squared impulse response."""
        return fft(squared_ir)
    
    def step4_5_normalize_and_magnitude(self, fft_result, total_energy):
        """
        Step 4: Normalize by total energy.
        Step 5: Take magnitude of complex MTF.
        Returns the Modulation Transfer Function (MTF).
        """
        mtf_complex = fft_result / total_energy
        mtf_magnitude = np.abs(mtf_complex)
        return mtf_magnitude
    
    def get_octave_band_filter(self, center_freq, order=2):
        """
        Create an octave band filter (Butterworth IIR filter).
        
        Args:
            center_freq: Center frequency in Hz
            order: Filter order
        
        Returns:
            Butter filter coefficients (b, a)
        """
        # Calculate octave band edges
        low_freq = center_freq / np.sqrt(2)
        high_freq = center_freq * np.sqrt(2)
        
        # Normalize frequencies to Nyquist frequency
        nyquist = self.fs / 2
        low_norm = low_freq / nyquist
        high_norm = high_freq / nyquist
        
        # Ensure normalized frequencies are in valid range
        low_norm = np.clip(low_norm, 0.001, 0.999)
        high_norm = np.clip(high_norm, 0.001, 0.999)
        
        # Design bandpass filter
        b, a = signal.butter(order, [low_norm, high_norm], btype='band')
        return b, a
    
    def compute_mtf_for_band(self, band_ir):
        """
        Compute MTF for a single octave band (Steps 1-5).
        
        Args:
            band_ir: Impulse response for the octave band
        
        Returns:
            MTF magnitude array
        """
        squared_ir = self.step1_square_impulse_response(band_ir)
        total_energy = self.step2_total_energy(squared_ir)
        
        if total_energy == 0:
            return np.zeros(len(squared_ir))
        
        fft_result = self.step3_fft_squared_ir(squared_ir)
        mtf = self.step4_5_normalize_and_magnitude(fft_result, total_energy)
        return mtf
    
    def get_mtf_value_at_frequency(self, mtf, frequency):
        """
        Extract MTF value at a specific modulation frequency.
        
        Args:
            mtf: MTF magnitude array
            frequency: Modulation frequency in Hz
        
        Returns:
            MTF value at the specified frequency
        """
        nyquist = self.fs / 2
        freq_resolution = nyquist / len(mtf)
        
        if frequency == 0:
            index = 0
        else:
            index = int(np.round(frequency / freq_resolution))
        
        # Ensure index is within bounds
        index = np.clip(index, 0, len(mtf) - 1)
        return mtf[index]
    
    def step7_extract_m_values(self, octave_mtfs):
        """
        Step 7: Extract m values (MTF amplitude at 14 modulation frequencies).
        
        Args:
            octave_mtfs: List of MTF arrays for each octave band
        
        Returns:
            2D array of m values (7 octave bands x 14 modulation frequencies)
        """
        m_values = np.zeros((len(self.octave_bands), len(self.sti_mod_freqs)))
        
        for i, mtf in enumerate(octave_mtfs):
            for j, mod_freq in enumerate(self.sti_mod_freqs):
                m_values[i, j] = self.get_mtf_value_at_frequency(mtf, mod_freq)
        
        return m_values
    
    def step8_m_to_snr(self, m_value):
        """
        Step 8: Convert m value to apparent signal-to-noise ratio (S/N) in dB.
        
        Formula: (S/N) = 10 * log10(m / (1 - m))
        
        Args:
            m_value: Modulation index value (0 to 1)
        
        Returns:
            Apparent S/N in dB
        """
        # Avoid division by zero and log of zero
        m_value = np.clip(m_value, 0.001, 0.999)
        
        snr = 10 * np.log10(m_value / (1 - m_value))
        return snr
    
    def step9_limit_snr_range(self, snr_array):
        """
        Step 9: Limit S/N values to ±15 dB range.
        
        Args:
            snr_array: Array of S/N values
        
        Returns:
            Limited S/N values
        """
        return np.clip(snr_array, -15, 15)
    
    def step10_mean_snr_per_octave(self, snr_values):
        """
        Step 10: Compute mean S/N for each octave band.
        
        Args:
            snr_values: 2D array of S/N values (7 octave bands x 14 frequencies)
        
        Returns:
            Array of mean S/N for each octave band
        """
        return np.mean(snr_values, axis=1)
    
    def step11_weighted_mean_snr(self, octave_means):
        """
        Step 11: Compute weighted mean S/N across octave bands.
        
        Args:
            octave_means: Array of mean S/N for each octave band
        
        Returns:
            Overall weighted mean S/N
        """
        return np.sum(octave_means * self.sti_weights)
    
    def step12_snr_to_sti(self, overall_snr):
        """
        Step 12: Convert overall mean S/N to STI value.
        
        Formula: STI = ((S/N) + 15) / 30
        
        Args:
            overall_snr: Overall mean apparent S/N in dB
        
        Returns:
            STI value (0 to 1)
        """
        sti = (overall_snr + 15) / 30
        return np.clip(sti, 0, 1)
    
    def compute_sti(self):
        """
        Compute the full STI value from the impulse response.
        
        Returns:
            STI value (0 to 1)
        """
        # Step 6: Filter impulse response into octave bands
        octave_mtfs = []
        
        for center_freq in self.octave_bands:
            b, a = self.get_octave_band_filter(center_freq)
            band_ir = signal.filtfilt(b, a, self.ir)
            mtf = self.compute_mtf_for_band(band_ir)
            octave_mtfs.append(mtf)
        
        # Step 7: Extract m values
        m_values = self.step7_extract_m_values(octave_mtfs)
        
        # Step 8: Convert m values to S/N
        snr_values = np.vectorize(self.step8_m_to_snr)(m_values)
        
        # Step 9: Limit S/N range
        snr_values = self.step9_limit_snr_range(snr_values)
        
        # Step 10: Compute mean S/N per octave band
        octave_means = self.step10_mean_snr_per_octave(snr_values)
        
        # Step 11: Weighted mean across octave bands
        overall_snr = self.step11_weighted_mean_snr(octave_means)
        
        # Step 12: Convert to STI
        sti = self.step12_snr_to_sti(overall_snr)
        
        return { "STI" : sti, "OctaveSNR" : octave_means, "SNR" : overall_snr }
    
    def compute_rasti(self):
        """
        Compute the Rapid Speech Transmission Index (RASTI).
        Uses only 500 Hz and 2 kHz octave bands.
        
        Returns:
            RASTI value (0 to 1)
        """
        # Filter for 500 Hz and 2 kHz bands
        band_500hz_ir = signal.filtfilt(*self.get_octave_band_filter(500), self.ir)
        band_2khz_ir = signal.filtfilt(*self.get_octave_band_filter(2000), self.ir)
        
        mtf_500hz = self.compute_mtf_for_band(band_500hz_ir)
        mtf_2khz = self.compute_mtf_for_band(band_2khz_ir)
        
        # Extract m values at specific modulation frequencies
        m_500hz = np.array([self.get_mtf_value_at_frequency(mtf_500hz, f) 
                           for f in self.rasti_500hz_freqs])
        m_2khz = np.array([self.get_mtf_value_at_frequency(mtf_2khz, f) 
                          for f in self.rasti_2khz_freqs])
        
        # Convert to S/N and limit range
        snr_500hz = self.step9_limit_snr_range(np.vectorize(self.step8_m_to_snr)(m_500hz))
        snr_2khz = self.step9_limit_snr_range(np.vectorize(self.step8_m_to_snr)(m_2khz))
        
        # Ordinary averaging (not weighted)
        overall_snr = (np.mean(snr_500hz) + np.mean(snr_2khz)) / 2
        
        # Convert to RASTI using same formula as STI
        rasti = self.step12_snr_to_sti(overall_snr)
        
        return {"RASTI" : rasti, "SNR" : overall_snr}


# Example usage
if __name__ == "__main__":
    # Example: Create a synthetic impulse response
    # In practice, you would load a measured impulse response
    
    sampling_rate = 48000  # 48 kHz
    duration = 2.0  # 2 seconds
    t = np.arange(0, duration, 1/sampling_rate)
    
    # Synthetic exponentially decaying impulse response
    # (simulating room reverberation)
    rt60 = 1.5  # Reverberation time in seconds
    decay = np.exp(-3 * np.log(10) * t / rt60)
    synthetic_ir = np.random.randn(len(t)) * decay
    
    # Create calculator and compute STI
    calculator = STICalculator(synthetic_ir, sampling_rate)
    
    sti, octave_means, overall_snr = calculator.compute_sti().values()
    rasti, rasti_snr = calculator.compute_rasti().values()
    
    print(f"Overall Mean S/N: {overall_snr:.2f} dB")
    print(f"STI Value: {sti:.3f}")
    print(f"\nMean S/N by Octave Band:")
    for freq, mean_snr in zip(calculator.octave_bands, octave_means):
        print(f"  {freq} Hz: {mean_snr:.2f} dB")
    
    print(f"\nRAST Mean S/N: {rasti_snr:.2f} dB")
    print(f"RASTI Value: {rasti:.3f}")