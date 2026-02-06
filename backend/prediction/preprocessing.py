"""
Real-time EEG preprocessing for seizure prediction.

This module provides preprocessing functions that match the training pipeline:
1. Common Average Reference (CAR)
2. Bandpass filtering (0.5-45 Hz)
3. Segmentation into 5-second windows
"""

import numpy as np
from scipy import signal
from typing import Tuple, Optional


# Standard 23-channel montage for CHB-MIT
STANDARD_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
    "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8", "T8-P8"
]


def common_average_reference(data: np.ndarray) -> np.ndarray:
    """
    Apply Common Average Reference (CAR) to EEG data.
    
    Args:
        data: EEG data of shape (n_samples, n_channels) or (n_channels, n_samples)
    
    Returns:
        CAR-referenced data with same shape as input
    """
    # Ensure data is (samples, channels) for processing
    if data.shape[0] == 23 and data.shape[1] != 23:
        data = data.T
        transposed = True
    else:
        transposed = False
    
    # Compute mean across channels and subtract
    mean_signal = np.mean(data, axis=1, keepdims=True)
    referenced = data - mean_signal
    
    if transposed:
        referenced = referenced.T
    
    return referenced


def bandpass_filter(
    data: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 45.0,
    fs: int = 256,
    order: int = 4,
) -> np.ndarray:
    """
    Apply bandpass filter to EEG data.
    
    Args:
        data: EEG data of shape (n_samples, n_channels)
        lowcut: Low cutoff frequency (Hz)
        highcut: High cutoff frequency (Hz)
        fs: Sampling frequency (Hz)
        order: Filter order
    
    Returns:
        Filtered data with same shape as input
    """
    nyquist = fs / 2
    low = lowcut / nyquist
    high = highcut / nyquist
    
    # Design Butterworth bandpass filter
    b, a = signal.butter(order, [low, high], btype='band')
    
    # Apply filter to each channel
    if data.ndim == 1:
        return signal.filtfilt(b, a, data)
    
    filtered = np.zeros_like(data)
    n_channels = data.shape[1] if data.shape[0] != 23 else data.shape[0]
    
    if data.shape[0] == 23 and data.shape[1] != 23:
        # Data is (channels, samples)
        for ch in range(n_channels):
            filtered[ch, :] = signal.filtfilt(b, a, data[ch, :])
    else:
        # Data is (samples, channels)
        for ch in range(n_channels):
            filtered[:, ch] = signal.filtfilt(b, a, data[:, ch])
    
    return filtered


def segment_eeg(
    data: np.ndarray,
    segment_samples: int = 1280,
    overlap_samples: int = 0,
) -> Tuple[np.ndarray, int]:
    """
    Segment EEG data into fixed-length windows.
    
    Args:
        data: EEG data of shape (n_samples, n_channels)
        segment_samples: Samples per segment (1280 = 5s @ 256Hz)
        overlap_samples: Overlap between segments
    
    Returns:
        Tuple of (segments array, number of segments)
        Segments shape: (n_segments, segment_samples, n_channels)
    """
    if data.shape[0] == 23 and data.shape[1] != 23:
        data = data.T  # Convert to (samples, channels)
    
    n_samples, n_channels = data.shape
    step = segment_samples - overlap_samples
    
    n_segments = (n_samples - segment_samples) // step + 1
    
    if n_segments <= 0:
        # Not enough data for even one segment
        return np.array([]), 0
    
    segments = np.zeros((n_segments, segment_samples, n_channels), dtype=np.float32)
    
    for i in range(n_segments):
        start = i * step
        end = start + segment_samples
        segments[i] = data[start:end, :]
    
    return segments, n_segments


def preprocess_eeg(
    raw_data: np.ndarray,
    sample_rate: int = 256,
    scale_to_uv: bool = True,
) -> np.ndarray:
    """
    Full preprocessing pipeline for EEG data.
    
    Args:
        raw_data: Raw EEG data of shape (n_samples, 23) or (23, n_samples)
        sample_rate: Sampling rate in Hz
        scale_to_uv: Whether to scale to microvolts (multiply by 1e6)
    
    Returns:
        Preprocessed segments of shape (n_segments, 1280, 23, 1)
        Ready for model inference
    """
    # Ensure shape is (samples, channels)
    if raw_data.shape[0] == 23 and raw_data.shape[1] != 23:
        raw_data = raw_data.T
    
    # Step 1: Common Average Reference
    data = common_average_reference(raw_data)
    
    # Step 2: Bandpass filter (0.5-45 Hz)
    data = bandpass_filter(data, lowcut=0.5, highcut=45.0, fs=sample_rate)
    
    # Step 3: Scale to microvolts (if input is in volts)
    if scale_to_uv:
        data = data * 1e6
    
    # Step 4: Segment into 5-second windows
    segments, n_segments = segment_eeg(data, segment_samples=1280, overlap_samples=0)
    
    if n_segments == 0:
        return np.array([])
    
    # Step 5: Add channel dimension for model input (n, 1280, 23, 1)
    segments = segments[..., np.newaxis]
    
    return segments.astype(np.float32)


def preprocess_single_segment(
    segment_data: np.ndarray,
    sample_rate: int = 256,
    scale_to_uv: bool = False,
) -> np.ndarray:
    """
    Preprocess a single 5-second segment (already segmented).
    
    Args:
        segment_data: Single segment of shape (1280, 23) or (23, 1280)
        sample_rate: Sampling rate in Hz
        scale_to_uv: Whether to scale to microvolts
    
    Returns:
        Preprocessed segment of shape (1, 1280, 23, 1)
    """
    # Ensure shape is (samples, channels)
    if segment_data.shape[0] == 23 and segment_data.shape[1] != 23:
        segment_data = segment_data.T
    
    # Apply CAR
    data = common_average_reference(segment_data)
    
    # Apply bandpass filter
    data = bandpass_filter(data, lowcut=0.5, highcut=45.0, fs=sample_rate)
    
    # Scale if needed
    if scale_to_uv:
        data = data * 1e6
    
    # Reshape for model: (1, 1280, 23, 1)
    return data.reshape(1, 1280, 23, 1).astype(np.float32)
