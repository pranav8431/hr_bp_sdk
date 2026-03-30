"""Reusable signal-processing utilities for rPPG/PPG pipelines."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def _as_1d_float_array(signal: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Convert input to a finite 1D float array."""
    arr = np.asarray(signal, dtype=np.float64).squeeze()
    if arr.ndim != 1:
        raise ValueError("signal must be a 1D array")
    if arr.size == 0:
        raise ValueError("signal must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError("signal must contain only finite values")
    return arr


def normalize_zscore(signal: np.ndarray | list[float] | tuple[float, ...], eps: float = 1e-8) -> np.ndarray:
    """Return z-score normalized signal."""
    x = _as_1d_float_array(signal)
    mean = float(np.mean(x))
    std = float(np.std(x))
    if std < eps:
        return np.zeros_like(x)
    return (x - mean) / std


def zscore_normalize(signal: np.ndarray | list[float] | tuple[float, ...], eps: float = 1e-8) -> np.ndarray:
    """Backward-compatible alias for z-score normalization."""
    return normalize_zscore(signal, eps=eps)


def bandpass_filter(
    signal: np.ndarray | list[float] | tuple[float, ...],
    fs: float,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filtering."""
    if fs <= 0:
        raise ValueError("fs must be > 0")
    if low_hz <= 0 or high_hz <= 0:
        raise ValueError("low_hz and high_hz must be > 0")
    if low_hz >= high_hz:
        raise ValueError("low_hz must be smaller than high_hz")

    x = _as_1d_float_array(signal)
    nyquist = 0.5 * fs
    if high_hz >= nyquist:
        raise ValueError("high_hz must be lower than Nyquist frequency")

    b, a = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="band")
    padlen = 3 * (max(len(a), len(b)) - 1)
    if x.size <= padlen:
        raise ValueError(
            f"signal length ({x.size}) too short for filtfilt with order={order}; "
            f"need more than {padlen} samples"
        )
    return filtfilt(b, a, x)


def detect_peaks(
    signal: np.ndarray | list[float] | tuple[float, ...],
    fs: float,
    min_bpm: float = 40.0,
    max_bpm: float = 220.0,
    prominence: Optional[float] = None,
) -> tuple[np.ndarray, dict]:
    """Detect physiological peaks from a 1D pulse signal."""
    if fs <= 0:
        raise ValueError("fs must be > 0")
    if min_bpm <= 0 or max_bpm <= 0:
        raise ValueError("min_bpm and max_bpm must be > 0")
    if min_bpm >= max_bpm:
        raise ValueError("min_bpm must be smaller than max_bpm")

    x = _as_1d_float_array(signal)
    max_freq_hz = max_bpm / 60.0
    min_distance = max(int(fs / max_freq_hz), 1)

    peaks, props = find_peaks(x, distance=min_distance, prominence=prominence)
    return peaks, props


def heart_rate_from_peaks(
    signal: np.ndarray | list[float] | tuple[float, ...],
    fs: float,
    min_bpm: float = 40.0,
    max_bpm: float = 220.0,
    prominence: Optional[float] = None,
) -> float:
    """Estimate BPM from temporal spacing between detected peaks."""
    peaks, _ = detect_peaks(
        signal=signal,
        fs=fs,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        prominence=prominence,
    )
    if peaks.size < 2:
        return float("nan")

    intervals_s = np.diff(peaks) / float(fs)
    mean_interval = float(np.mean(intervals_s))
    if mean_interval <= 0:
        return float("nan")
    bpm = 60.0 / mean_interval
    if bpm < min_bpm or bpm > max_bpm:
        return float("nan")
    return bpm


def heart_rate_from_fft(
    signal: np.ndarray | list[float] | tuple[float, ...],
    fs: float,
    min_bpm: float = 40.0,
    max_bpm: float = 220.0,
) -> float:
    """Estimate BPM from dominant FFT peak in the physiological band."""
    if fs <= 0:
        raise ValueError("fs must be > 0")
    if min_bpm <= 0 or max_bpm <= 0:
        raise ValueError("min_bpm and max_bpm must be > 0")
    if min_bpm >= max_bpm:
        raise ValueError("min_bpm must be smaller than max_bpm")

    x = normalize_zscore(signal)
    n = x.size
    if n < 2:
        return float("nan")

    window = np.hanning(n)
    xw = x * window
    spectrum = np.abs(np.fft.rfft(xw))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    min_hz = min_bpm / 60.0
    max_hz = max_bpm / 60.0
    mask = (freqs >= min_hz) & (freqs <= max_hz)
    if not np.any(mask):
        return float("nan")

    masked_spectrum = spectrum[mask]
    masked_freqs = freqs[mask]
    if masked_spectrum.size == 0 or np.all(masked_spectrum == 0):
        return float("nan")

    dominant_hz = float(masked_freqs[np.argmax(masked_spectrum)])
    return dominant_hz * 60.0


def heart_rate_fft(
    signal: np.ndarray | list[float] | tuple[float, ...],
    fs: float,
    min_bpm: float = 40.0,
    max_bpm: float = 220.0,
) -> float:
    """Backward-compatible alias for FFT heart-rate estimation."""
    return heart_rate_from_fft(signal=signal, fs=fs, min_bpm=min_bpm, max_bpm=max_bpm)


def moving_average(values: list[float] | np.ndarray, window: int = 5) -> Optional[float]:
    """Return the latest moving-average value, or None if no values."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return None
    w = max(int(window), 1)
    return float(np.mean(arr[-w:]))


__all__ = [
    "bandpass_filter",
    "normalize_zscore",
    "zscore_normalize",
    "detect_peaks",
    "heart_rate_from_peaks",
    "heart_rate_from_fft",
    "heart_rate_fft",
    "moving_average",
]
