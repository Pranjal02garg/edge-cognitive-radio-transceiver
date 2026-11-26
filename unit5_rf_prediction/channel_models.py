"""
Unit 5: RF Propagation Channel Models
Implements realistic wireless channel propagation models:
- Free Space Path Loss (FSPL)
- Log-Distance Path Loss with Log-Normal Shadowing
- Okumura-Hata Urban/Suburban Model
- Multipath Fading: Rayleigh (NLOS) and Rician (LOS)
- Thermal Noise & Received SNR Generation
"""

import numpy as np

class RFChannelSimulator:
    def __init__(self, fc_hz=2.4e9, bandwidth_hz=20e6, noise_figure_db=5.0, temp_kelvin=290.0):
        """
        Parameters:
            fc_hz: Carrier frequency in Hz (e.g., 2.4 GHz ISM band or 5 GHz)
            bandwidth_hz: Channel bandwidth in Hz (e.g., 20 MHz)
            noise_figure_db: Receiver noise figure in dB
            temp_kelvin: Ambient temperature in Kelvin
        """
        self.fc = fc_hz
        self.bw = bandwidth_hz
        self.c = 3e8  # speed of light in m/s
        self.wavelength = self.c / self.fc
        
        # Thermal noise power calculation: P_noise = k_B * T * B * NF
        k_b = 1.380649e-23  # Boltzmann constant
        noise_watts = k_b * temp_kelvin * self.bw
        noise_dbm = 10 * np.log10(noise_watts * 1000)
        self.noise_floor_dbm = noise_dbm + noise_figure_db

    def free_space_path_loss(self, distance_m):
        """Free space path loss in dB: FSPL = 20*log10(4*pi*d/lambda)"""
        d = np.maximum(distance_m, 1.0)
        return 20 * np.log10(4 * np.pi * d / self.wavelength)

    def log_distance_path_loss(self, distance_m, ple=3.2, d0=1.0, shadow_sigma_db=4.0):
        """
        Log-Distance Path Loss with Log-Normal Shadowing.
        PL(d) = PL(d0) + 10 * ple * log10(d / d0) + X_sigma
        ple: Path Loss Exponent (2.0 = free space, 2.7-3.5 = urban, 4.0-6.0 = obstructed)
        shadow_sigma_db: Standard deviation of log-normal shadowing in dB
        """
        d = np.maximum(distance_m, d0)
        pl_d0 = 20 * np.log10(4 * np.pi * d0 / self.wavelength)
        path_loss_db = pl_d0 + 10 * ple * np.log10(d / d0)
        shadowing_db = np.random.normal(0, shadow_sigma_db, size=np.shape(distance_m))
        return path_loss_db + shadowing_db

    def okumura_hata_path_loss(self, distance_km, h_tx=30.0, h_rx=1.5, environment='suburban'):
        """
        Okumura-Hata model for macro-cellular propagation (150 MHz - 1500 MHz).
        distance_km: Distance in km (1 - 20 km)
        h_tx: Base station antenna height in meters (30 - 200 m)
        h_rx: Mobile station antenna height in meters (1 - 10 m)
        """
        f_mhz = min(self.fc / 1e6, 1500.0)
        d_km = np.maximum(distance_km, 0.1)
        
        # Mobile antenna correction factor a(h_rx) for medium-small city
        a_hrx = (1.1 * np.log10(f_mhz) - 0.7) * h_rx - (1.56 * np.log10(f_mhz) - 0.8)
        
        # Standard urban formula
        pl_urban = (69.55 + 26.16 * np.log10(f_mhz) - 13.82 * np.log10(h_tx) 
                    - a_hrx + (44.9 - 6.55 * np.log10(h_tx)) * np.log10(d_km))
        
        if environment == 'suburban':
            # Suburban correction
            pl = pl_urban - 2 * (np.log10(f_mhz / 28.0))**2 - 5.4
        elif environment == 'rural':
            # Open/rural correction
            pl = pl_urban - 4.78 * (np.log10(f_mhz))**2 + 18.33 * np.log10(f_mhz) - 40.94
        else:
            pl = pl_urban
        return pl

    def sample_fast_fading(self, n_samples=1, channel_type='rayleigh', k_factor_db=6.0):
        """
        Simulates fast multipath fading envelope in dB:
        - Rayleigh: Non-Line-of-Sight (NLOS)
        - Rician: Line-of-Sight (LOS) with dominant K factor
        """
        if channel_type == 'rayleigh':
            # Complex Gaussian h = (X + jY) / sqrt(2), X, Y ~ N(0, 1)
            h_real = np.random.normal(0, 1/np.sqrt(2), n_samples)
            h_imag = np.random.normal(0, 1/np.sqrt(2), n_samples)
            h_mag = np.sqrt(h_real**2 + h_imag**2)
            fading_db = 20 * np.log10(np.maximum(h_mag, 1e-4))
        else: # Rician
            k_lin = 10**(k_factor_db / 10.0)
            mu = np.sqrt(k_lin / (k_lin + 1))
            sigma = np.sqrt(1 / (2 * (k_lin + 1)))
            h_real = np.random.normal(mu, sigma, n_samples)
            h_imag = np.random.normal(0, sigma, n_samples)
            h_mag = np.sqrt(h_real**2 + h_imag**2)
            fading_db = 20 * np.log10(np.maximum(h_mag, 1e-4))
        return fading_db

    def simulate_transmission(self, tx_power_dbm, distance_m, ple=3.0, channel_type='rayleigh', k_factor_db=6.0):
        """
        Full end-to-end link budget calculation:
        Rx_Power = Tx_Power - PathLoss - Fading
        SNR = Rx_Power - NoiseFloor
        """
        n_samples = len(distance_m) if hasattr(distance_m, '__len__') else 1
        pl_db = self.log_distance_path_loss(distance_m, ple=ple)
        fading_db = self.sample_fast_fading(n_samples=n_samples, channel_type=channel_type, k_factor_db=k_factor_db)
        
        rx_power_dbm = tx_power_dbm - pl_db + fading_db
        snr_db = rx_power_dbm - self.noise_floor_dbm
        return rx_power_dbm, snr_db, pl_db


def generate_rf_dataset(num_samples=2500, random_seed=42):
    """
    Generates a structured dataset containing RF propagation parameters,
    environmental features, distance, and ground truth SNR for ML training.
    """
    np.random.seed(random_seed)
    simulator = RFChannelSimulator()
    
    # Feature ranges
    distance_m = np.random.uniform(5.0, 500.0, num_samples)
    tx_power_dbm = np.random.choice([10.0, 14.0, 17.0, 20.0, 23.0], size=num_samples)
    ple = np.random.uniform(2.2, 4.5, num_samples)  # environment roughness / indoor / outdoor
    humidity_pct = np.random.uniform(20.0, 95.0, num_samples)
    temperature_c = np.random.uniform(-5.0, 45.0, num_samples)
    antenna_gain_tx_dbi = np.random.choice([2.15, 3.0, 5.0, 9.0], size=num_samples)
    antenna_gain_rx_dbi = np.random.choice([0.0, 2.15, 3.0], size=num_samples)
    is_los = np.random.choice([0, 1], size=num_samples, p=[0.4, 0.6])
    
    # Calculate path loss & fading
    rx_power = np.zeros(num_samples)
    snr_ground_truth = np.zeros(num_samples)
    
    for i in range(num_samples):
        ch_type = 'rician' if is_los[i] == 1 else 'rayleigh'
        p_rx, snr, _ = simulator.simulate_transmission(
            tx_power_dbm=tx_power_dbm[i] + antenna_gain_tx_dbi[i] + antenna_gain_rx_dbi[i],
            distance_m=distance_m[i],
            ple=ple[i],
            channel_type=ch_type,
            k_factor_db=8.0
        )
        rx_power[i] = float(np.squeeze(p_rx))
        snr_ground_truth[i] = float(np.squeeze(snr))
        
    X = np.column_stack([
        distance_m,
        tx_power_dbm,
        ple,
        humidity_pct,
        temperature_c,
        antenna_gain_tx_dbi,
        antenna_gain_rx_dbi,
        is_los
    ])
    feature_names = [
        "distance_m", "tx_power_dbm", "path_loss_exponent",
        "humidity_pct", "temperature_c", "tx_antenna_gain_dbi",
        "rx_antenna_gain_dbi", "is_los"
    ]
    y = snr_ground_truth
    return X, y, feature_names
