import numpy as np

def range_processing(frame, window_type_1d=None, axis=-1):
    """
    Performs 1D FFT on ADC samples to get range dimension.
    frame: (num_chirps, RX, num_samples)
    """

    # 1D window
    if window_type_1d == 'hann':
        win = np.hanning(frame.shape[axis])
        frame = frame * win
    # else: window yok → frame olduğu gibi FFT yapılır

    fft_data = np.fft.fft(frame, axis=axis)
    return np.abs(fft_data)


def doppler_processing(range_fft,
                       num_tx_antennas=2,
                       interleaved=True,
                       clutter_removal_enabled=False,
                       window_type_2d=None,
                       accumulate=True):
    """
    Simplified Doppler FFT + virtual antenna combination.
    Input range_fft shape: (num_chirps, RX, range_bins)
    """

    num_chirps = range_fft.shape[0]
    num_rx = range_fft.shape[1]
    num_range_bins = range_fft.shape[2]

    # 2D Doppler window
    if window_type_2d == 'hann':
        dop_win = np.hanning(num_chirps).reshape(num_chirps, 1, 1)
    else:
        dop_win = np.ones((num_chirps, 1, 1))

    # Doppler FFT
    doppler_fft = np.fft.fftshift(
        np.fft.fft(range_fft * dop_win, axis=0),
        axes=0
    )
    # doppler_fft shape: (doppler_bins=num_chirps, RX, range_bins)

    # accumulate=True → Range-Doppler (RD)
    if accumulate:
        # RX antenleri topla
        rd_map = np.sum(np.abs(doppler_fft), axis=1)
        # shape: (range_bins, doppler_bins)
        rd_map = rd_map.transpose(1, 0)
        return rd_map, None

    # accumulate=False → antenleri ayrı bırak (Angle-Doppler / AoA için)
    # doppler_fft shape: (doppler, rx, range)
    # Bizim ihtiyacımız: (range, doppler, rx)
    ad = doppler_fft.transpose(2, 0, 1)
    return None, ad
