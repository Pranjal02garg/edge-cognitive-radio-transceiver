"""
Unit 4: Speech Dataset Generator for Voice-Controlled Transceiver
Synthesizes acoustic keyword audio patterns:
1. "TRANSMIT"
2. "EMERGENCY"
3. "STANDBY"
4. "SCAN"
5. "BACKGROUND"
Includes formant synthesis, harmonic pitches, plosive/fricative noise bursts, and AWGN.
"""

import numpy as np
from .audio_features import extract_mfcc

KEYWORD_LABELS = ["TRANSMIT", "EMERGENCY", "STANDBY", "SCAN", "BACKGROUND"]

def synthesize_vowel(duration, sample_rate, f0, f1, f2, f3):
    """Source-filter model for vowel sound synthesis with fundamental pitch and formants."""
    n_samples = int(duration * sample_rate)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    
    # Glottal pulse train
    source = np.zeros(n_samples)
    period = int(sample_rate / f0)
    source[::period] = 1.0
    
    # Resonators for formants F1, F2, F3
    output = np.zeros(n_samples)
    for f, bw in [(f1, 80), (f2, 100), (f3, 120)]:
        # Damped sine impulse response
        decay = np.exp(-np.pi * bw * t[:min(500, n_samples)])
        carrier = np.sin(2 * np.pi * f * t[:min(500, n_samples)])
        ir = decay * carrier
        output += np.convolve(source, ir, mode='same')
        
    return output

def synthesize_keyword_audio(keyword, sample_rate=16000, duration=1.0):
    """Generates acoustic waveform representing one spoken command word."""
    n_samples = int(duration * sample_rate)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    audio = np.zeros(n_samples)
    
    # Random speaker pitch variation (110 Hz to 220 Hz)
    f0 = np.random.uniform(120, 200)
    
    if keyword == "TRANSMIT":
        # Consonant /t/ burst + /r/ + /ae/ + /n/ + /z/ + /m/ + /ih/ + /t/
        t_burst = np.random.normal(0, 0.4, int(0.1 * sample_rate)) * np.exp(-t[:int(0.1*sample_rate)]*40)
        vowel1 = synthesize_vowel(0.35, sample_rate, f0, 660, 1720, 2410)
        fricative = np.random.normal(0, 0.25, int(0.15 * sample_rate)) * np.sin(2*np.pi*4500*t[:int(0.15*sample_rate)])
        vowel2 = synthesize_vowel(0.3, sample_rate, f0*0.95, 390, 1990, 2550)
        
        seg = np.concatenate([t_burst, vowel1, fricative, vowel2])
        audio[:min(len(seg), n_samples)] = seg[:min(len(seg), n_samples)]
        
    elif keyword == "EMERGENCY":
        # /eh/ + /m/ + /er/ + /j/ + /en/ + /s/ + /ee/
        v1 = synthesize_vowel(0.2, sample_rate, f0*1.1, 530, 1840, 2480)
        v2 = synthesize_vowel(0.25, sample_rate, f0*1.05, 490, 1350, 1690)
        v3 = synthesize_vowel(0.25, sample_rate, f0, 530, 1840, 2480)
        s_sound = np.random.normal(0, 0.3, int(0.15 * sample_rate)) * np.sin(2*np.pi*6000*t[:int(0.15*sample_rate)])
        v4 = synthesize_vowel(0.15, sample_rate, f0*0.9, 270, 2290, 3010)
        
        seg = np.concatenate([v1, v2, v3, s_sound, v4])
        audio[:min(len(seg), n_samples)] = seg[:min(len(seg), n_samples)]
        
    elif keyword == "STANDBY":
        # /s/ fricative + /t/ + /ae/ + /n/ + /d/ + /b/ + /ay/
        s_sound = np.random.normal(0, 0.35, int(0.18 * sample_rate)) * np.sin(2*np.pi*5000*t[:int(0.18*sample_rate)])
        v1 = synthesize_vowel(0.35, sample_rate, f0, 660, 1720, 2410)
        burst = np.random.normal(0, 0.2, int(0.08 * sample_rate))
        v2 = synthesize_vowel(0.35, sample_rate, f0*0.92, 750, 1200, 2500)
        
        seg = np.concatenate([s_sound, v1, burst, v2])
        audio[:min(len(seg), n_samples)] = seg[:min(len(seg), n_samples)]
        
    elif keyword == "SCAN":
        # /s/ + /k/ + /ae/ + /n/
        s_sound = np.random.normal(0, 0.35, int(0.22 * sample_rate)) * np.sin(2*np.pi*5500*t[:int(0.22*sample_rate)])
        k_burst = np.random.normal(0, 0.25, int(0.08 * sample_rate)) * np.exp(-t[:int(0.08*sample_rate)]*50)
        vowel = synthesize_vowel(0.45, sample_rate, f0, 660, 1720, 2410)
        
        seg = np.concatenate([s_sound, k_burst, vowel])
        audio[:min(len(seg), n_samples)] = seg[:min(len(seg), n_samples)]
        
    else: # BACKGROUND
        # Gentle ambient room noise / mic hiss
        audio = np.random.normal(0, 0.05, n_samples)
        
    # Normalize and add small ambient noise
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    audio += np.random.normal(0, 0.02, n_samples)
    return audio

def generate_speech_dataset(samples_per_class=120, sample_rate=16000, target_frames=98, num_mfcc=13):
    """
    Generates a full dataset of MFCC matrices for all keywords.
    Returns:
        X: (N, 1, num_mfcc, target_frames) for 2D CNN input
        y: (N,) class index
    """
    X_list = []
    y_list = []
    
    for cls_idx, kw in enumerate(KEYWORD_LABELS):
        for _ in range(samples_per_class):
            sig = synthesize_keyword_audio(kw, sample_rate=sample_rate)
            mfcc, _ = extract_mfcc(sig, sample_rate=sample_rate, num_cepstral=num_mfcc)
            
            # Pad or truncate to fixed target_frames
            if mfcc.shape[0] < target_frames:
                pad = np.zeros((target_frames - mfcc.shape[0], num_mfcc))
                mfcc = np.vstack([mfcc, pad])
            else:
                mfcc = mfcc[:target_frames, :]
                
            # Shape for 2D CNN: (1, num_mfcc, target_frames)
            feat = mfcc.T[np.newaxis, :, :] # (1, 13, 98)
            X_list.append(feat)
            y_list.append(cls_idx)
            
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    
    perm = np.random.permutation(len(y))
    return X[perm], y[perm], KEYWORD_LABELS
