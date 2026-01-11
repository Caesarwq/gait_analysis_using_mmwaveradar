import numpy as np

class DCA1000:
    """
    Minimal DCA1000 binary parser for complex radar samples.
    Converts raw interleaved ADC data into (chirps, rx, samples).
    """

    @staticmethod
    def organize(raw_frame, num_chirps, num_rx, num_samples):
        """
        raw_frame: uint16 array, interleaved real/imag ADC values
        dönüş: complex64 array -> (num_chirps, num_rx, num_samples)
        """
        # uint16 -> int16 dönüşümü
        iq = raw_frame.astype(np.int16)

        # 2 * num_chirps * num_rx * num_samples değer var (I ve Q)
        iq = iq.reshape(-1, 2)

        complex_samples = iq[:, 0] + 1j * iq[:, 1]
        complex_samples = complex_samples.astype(np.complex64)

        # (chirps × rx × samples)
        return complex_samples.reshape(num_chirps, num_rx, num_samples)
