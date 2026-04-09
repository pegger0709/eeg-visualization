"""
This module contains the functions to filter the data.
"""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, savgol_filter as scipy_savgol_filter


def bandpass_filter(data, fs, lowcut=0.5, highcut=35.0, order=4):
    """
    Bandpass filter data.
    
    Parameters:
    -----------
    data : array-like
        Input signal data
    fs : float
        Sampling frequency in Hz
    lowcut : float
        Low cutoff frequency in Hz (default: 0.5)
    highcut : float
        High cutoff frequency in Hz (default: 35.0)
    order : int
        Filter order (default: 4)
    
    Returns:
    --------
    filtered_data : ndarray
        Filtered signal
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)


def highpass_filter(data, fs, cutoff=0.5, order=4):
    """
    Highpass filter data to remove low-frequency drifts and baseline wander.
    
    Parameters:
    -----------
    data : array-like
        Input signal data
    fs : float
        Sampling frequency in Hz
    cutoff : float
        Cutoff frequency in Hz (default: 0.5)
    order : int
        Filter order (default: 4)
    
    Returns:
    --------
    filtered_data : ndarray
        Filtered signal
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high')
    return filtfilt(b, a, data)


def lowpass_filter(data, fs, cutoff=35.0, order=4):
    """
    Lowpass filter data to remove high-frequency noise.
    
    Parameters:
    -----------
    data : array-like
        Input signal data
    fs : float
        Sampling frequency in Hz
    cutoff : float
        Cutoff frequency in Hz (default: 35.0)
    order : int
        Filter order (default: 4)
    
    Returns:
    --------
    filtered_data : ndarray
        Filtered signal
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, data)


def notch_filter(data, fs, freq=50.0, quality=30.0):
    """
    Notch filter to remove powerline noise (e.g., 50 Hz or 60 Hz).
    
    Parameters:
    -----------
    data : array-like
        Input signal data
    fs : float
        Sampling frequency in Hz
    freq : float
        Frequency to notch out in Hz (default: 50.0)
    quality : float
        Quality factor. Higher Q means narrower notch (default: 30.0)
    
    Returns:
    --------
    filtered_data : ndarray
        Filtered signal
    """
    nyq = 0.5 * fs
    freq_norm = freq / nyq
    b, a = iirnotch(freq_norm, quality)
    return filtfilt(b, a, data)


def savgol_filter(data, window_length=None, polyorder=3, deriv=0, delta=1.0):
    """
    Savitzky-Golay filter for smoothing and denoising.
    
    This filter fits a polynomial to a sliding window of the signal,
    which is useful for smoothing while preserving signal features.
    
    Parameters:
    -----------
    data : array-like
        Input signal data
    window_length : int, optional
        Length of the filter window (must be odd). If None, uses 5% of data length
    polyorder : int
        Order of the polynomial used to fit samples (default: 3)
    deriv : int
        Order of derivative to compute (default: 0, i.e., smoothing)
    delta : float
        Spacing of samples (default: 1.0)
    
    Returns:
    --------
    filtered_data : ndarray
        Filtered signal
    """
    data = np.asarray(data)
    
    if len(data) < 3:
        # Savitzky-Golay requires at least 3 points
        return data
    
    if window_length is None:
        # Default to ~5% of data length, ensuring it's odd
        window_length = max(5, int(len(data) * 0.05))
        if window_length % 2 == 0:
            window_length += 1
    
    # Ensure window_length is odd and less than data length
    window_length = min(window_length, len(data))
    if window_length % 2 == 0:
        window_length -= 1
    
    # Ensure minimum window length for polyorder
    if window_length < polyorder + 1:
        window_length = polyorder + 1
        if window_length % 2 == 0:
            window_length += 1
        window_length = min(window_length, len(data))
    
    return scipy_savgol_filter(data, window_length, polyorder, deriv=deriv, delta=delta)


def ema_filter(data, alpha=0.1):
    """
    Exponential Moving Average (EMA) filter for smoothing.
    
    EMA gives more weight to recent samples, making it useful for
    real-time smoothing applications.
    
    Parameters:
    -----------
    data : array-like
        Input signal data
    alpha : float
        Smoothing factor (0 < alpha <= 1). Smaller values give more smoothing.
        alpha = 1 means no smoothing (default: 0.1)
    
    Returns:
    --------
    filtered_data : ndarray
        Filtered signal
    """
    data = np.asarray(data)
    
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    
    filtered = np.zeros_like(data)
    filtered[0] = data[0]
    
    for i in range(1, len(data)):
        filtered[i] = alpha * data[i] + (1 - alpha) * filtered[i - 1]
    
    return filtered