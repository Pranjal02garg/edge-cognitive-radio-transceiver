"""
Unit 1: RF Modulation Dataset Generator (RadioML-style Synthetic Generator)
Generates baseband In-Phase and Quadrature (I/Q) signals for 8 digital modulations:
BPSK, QPSK, 8PSK, 16QAM, 64QAM, BFSK, CPFSK, PAM4.
Applies carrier frequency offset, phase jitter, and AWGN across SNR levels [-10 dB to +20 dB].
"""

import numpy as np

MODULATION_CLASSES = [
    "BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "BFSK", "CPFSK", "PAM4"
]

def generate_iq_symbols(mod_type, num_symbols):
    """Generates complex constellation symbols for the requested modulation type."""
    if mod_type == "BPSK":
        bits = np.random.randint(0, 2, num_symbols)
        return 2 * bits - 1 + 0j
        
    elif mod_type == "QPSK":
        bits = np.random.randint(0, 4, num_symbols)
        mapping = {0: 1+1j, 1: -1+1j, 2: -1-1j, 3: 1-1j}
        symbols = np.array([mapping[b] for b in bits])
        return symbols / np.sqrt(2)
        
    elif mod_type == "8PSK":
        phases = np.random.randint(0, 8, num_symbols) * (2 * np.pi / 8)
        return np.cos(phases) + 1j * np.sin(phases)
        
    elif mod_type == "16QAM":
        # 16-QAM grid: {-3, -1, 1, 3} x {-3, -1, 1, 3}
        re = np.random.choice([-3, -1, 1, 3], num_symbols)
        im = np.random.choice([-3, -1, 1, 3], num_symbols)
        return (re + 1j * im) / np.sqrt(10)
        
    elif mod_type == "64QAM":
        levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
        re = np.random.choice(levels, num_symbols)
        im = np.random.choice(levels, num_symbols)
        return (re + 1j * im) / np.sqrt(42)
        
    elif mod_type == "BFSK":
        bits = np.random.randint(0, 2, num_symbols)
        freqs = np.where(bits == 0, -0.2, 0.2)
        t = np.arange(num_symbols)
        return np.exp(1j * 2 * np.pi * freqs * t)
        
    elif mod_type == "CPFSK":
        bits = 2 * np.random.randint(0, 2, num_symbols) - 1
        h = 0.5  # modulation index
        phase = np.cumsum(np.pi * h * bits)
        return np.exp(1j * phase)
        
    elif mod_type == "PAM4":
        levels = np.array([-3, -1, 1, 3])
        syms = np.random.choice(levels, num_symbols)
        return (syms / np.sqrt(5)) + 0j
    else:
        raise ValueError(f"Unknown modulation: {mod_type}")

def generate_rf_signal_sample(mod_type, snr_db, sample_len=128, sps=4):
    """
    Synthesizes a realistic I/Q time-series sample of length `sample_len` (128 samples).
    Includes pulse shaping, carrier offset, and AWGN noise for the specified SNR.
    """
    num_symbols = int(sample_len / sps) + 8
    symbols = generate_iq_symbols(mod_type, num_symbols)
    
    # Upsample by sps
    upsampled = np.zeros(num_symbols * sps, dtype=complex)
    upsampled[::sps] = symbols
    
    # Pulse shaping filter (Root Raised Cosine / Gaussian approximation)
    t = np.linspace(-2, 2, 4 * sps + 1)
    pulse = np.sinc(t) * np.cos(np.pi * 0.35 * t) / (1 - (2 * 0.35 * t)**2 + 1e-8)
    pulse = pulse / np.sqrt(np.sum(pulse**2))
    
    filtered = np.convolve(upsampled, pulse, mode='same')
    
    # Take center sample_len points
    start_idx = (len(filtered) - sample_len) // 2
    signal = filtered[start_idx : start_idx + sample_len]
    
    # Add random phase offset and small carrier frequency offset
    phi0 = np.random.uniform(0, 2 * np.pi)
    df = np.random.uniform(-0.02, 0.02)
    t_axis = np.arange(sample_len)
    signal = signal * np.exp(1j * (2 * np.pi * df * t_axis + phi0))
    
    # Normalize signal power to 1.0
    sig_power = np.mean(np.abs(signal)**2)
    if sig_power > 0:
        signal = signal / np.sqrt(sig_power)
        
    # Add AWGN noise according to target SNR (dB)
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = 1.0 / snr_linear
    noise = (np.random.normal(0, np.sqrt(noise_power / 2), sample_len) +
             1j * np.random.normal(0, np.sqrt(noise_power / 2), sample_len))
    
    noisy_signal = signal + noise
    
    # Return 2x128 array: row 0 = In-phase (I), row 1 = Quadrature (Q)
    iq_data = np.zeros((2, sample_len), dtype=np.float32)
    iq_data[0, :] = np.real(noisy_signal)
    iq_data[1, :] = np.imag(noisy_signal)
    return iq_data

def create_modulation_dataset(samples_per_mod_snr=100, snr_range=(-10, 20, 5), random_seed=42):
    """
    Creates an entire labeled dataset spanning all modulations and SNR ranges.
    Returns:
        X: shape (N, 2, 128)
        y: shape (N,) class integers 0..7
        snrs: shape (N,) SNR in dB for each sample
    """
    np.random.seed(random_seed)
    snr_levels = list(range(snr_range[0], snr_range[1] + 1, snr_range[2]))
    
    X_list = []
    y_list = []
    snr_list = []
    
    for mod_idx, mod_name in enumerate(MODULATION_CLASSES):
        for snr in snr_levels:
            for _ in range(samples_per_mod_snr):
                sample = generate_rf_signal_sample(mod_name, snr, sample_len=128)
                X_list.append(sample)
                y_list.append(mod_idx)
                snr_list.append(snr)
                
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    snrs = np.array(snr_list, dtype=np.float32)
    
    # Shuffle
    perm = np.random.permutation(len(y))
    return X[perm], y[perm], snrs[perm], MODULATION_CLASSES
