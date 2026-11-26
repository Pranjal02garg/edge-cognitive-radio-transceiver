"""
Unit 4: Speech Preprocessing & Feature Extraction
Implements fundamental speech processing operations:
- Pre-emphasis filtering
- Framing and Windowing (Hamming & Hann)
- Zero-Crossing Rate (ZCR)
- Short-Time Energy & Pitch Estimation
- Mel-Filterbank and Mel-Frequency Cepstral Coefficients (MFCC)
"""

import numpy as np
from scipy.fftpack import dct

def pre_emphasis(signal, alpha=0.97):
    """Accentuates high frequencies: y[n] = x[n] - alpha * x[n-1]"""
    return np.append(signal[0], signal[1:] - alpha * signal[:-1])

def frame_signal(signal, frame_len, frame_step):
    """
    Splits continuous 1D audio signal into overlapping 2D frames.
    signal: 1D array
    frame_len: number of samples per frame
    frame_step: hop size in samples
    """
    sig_len = len(signal)
    if sig_len <= frame_len:
        num_frames = 1
    else:
        num_frames = 1 + int(np.ceil((1.0 * sig_len - frame_len) / frame_step))
        
    pad_len = int((num_frames - 1) * frame_step + frame_len)
    zeros = np.zeros(pad_len - sig_len)
    padded = np.concatenate((signal, zeros))
    
    indices = (np.tile(np.arange(0, frame_len), (num_frames, 1)) +
               np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T)
    frames = padded[indices.astype(np.int32, copy=False)]
    return frames

def apply_window(frames, window_type="hamming"):
    """Applies Hamming or Hann window to each frame to reduce spectral leakage."""
    frame_len = frames.shape[1]
    if window_type == "hamming":
        window = np.hamming(frame_len)
    elif window_type == "hann":
        window = np.hanning(frame_len)
    else:
        window = np.ones(frame_len)
    return frames * window

def compute_zero_crossing_rate(frames):
    """
    Computes Zero Crossing Rate (ZCR) for each frame.
    Key discriminator between voiced (low ZCR) and unvoiced/fricatives (high ZCR).
    """
    signs = np.sign(frames)
    signs[signs == 0] = -1
    zcr = np.mean(np.abs(signs[:, 1:] - signs[:, :-1]) / 2.0, axis=1)
    return zcr

def compute_short_time_energy(frames):
    """Computes Short-Time Energy (STE) of each frame."""
    return np.sum(frames ** 2, axis=1)

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)

def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595.0) - 1)

def get_mel_filterbanks(nfilt=26, nfft=512, sample_rate=16000, low_freq=0, high_freq=None):
    """Constructs triangular Mel-spaced filterbanks."""
    high_freq = high_freq or sample_rate / 2.0
    low_mel = hz_to_mel(low_freq)
    high_mel = hz_to_mel(high_freq)
    mel_points = np.linspace(low_mel, high_mel, nfilt + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((nfft + 1) * hz_points / sample_rate).astype(int)
    
    fbank = np.zeros((nfilt, int(nfft / 2 + 1)))
    for m in range(1, nfilt + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]
        
        for k in range(f_m_minus, f_m):
            if f_m != f_m_minus:
                fbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus != f_m:
                fbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    return fbank

def extract_mfcc(signal, sample_rate=16000, frame_size_ms=25, frame_stride_ms=10, 
                 num_cepstral=13, nfilt=26, nfft=512):
    """
    Full pipeline: Pre-emphasis -> Framing -> Windowing -> FFT -> Mel Filterbank -> Log -> DCT
    Returns: (num_frames, num_cepstral) MFCC feature matrix
    """
    pre = pre_emphasis(signal)
    frame_len = int(round(frame_size_ms * sample_rate / 1000.0))
    frame_step = int(round(frame_stride_ms * sample_rate / 1000.0))
    
    frames = frame_signal(pre, frame_len, frame_step)
    windowed_frames = apply_window(frames, window_type="hamming")
    
    # Power spectrum
    mag_frames = np.absolute(np.fft.rfft(windowed_frames, nfft))
    pow_frames = ((1.0 / nfft) * (mag_frames ** 2))
    
    # Mel Filterbanks
    fbanks = get_mel_filterbanks(nfilt=nfilt, nfft=nfft, sample_rate=sample_rate)
    filter_banks = np.dot(pow_frames, fbanks.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    log_fbanks = np.log(filter_banks)
    
    # Discrete Cosine Transform (DCT)
    mfcc = dct(log_fbanks, type=2, axis=1, norm='ortho')[:, :num_cepstral]
    
    # Cepstral Mean Normalization
    mfcc -= (np.mean(mfcc, axis=0) + 1e-8)
    return mfcc, log_fbanks
