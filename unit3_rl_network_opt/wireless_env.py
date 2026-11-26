"""
Unit 3: Wireless Link Adaptation & Bandwidth Management Environment
Formulates dynamic network optimization as a Markov Decision Process (MDP):
- State: [Predicted_SNR, Buffer_Queue, Channel_Interference, Battery_Pct, Emergency_Flag]
- Action: Discrete Transmission Modes (Standby, BPSK, QPSK, 16QAM, 64QAM)
- Reward: Throughput - Packet Drop Penalty - Energy Cost + Emergency Priority Bonus
"""

import numpy as np

# Transmission Actions: (Modulation, Tx_Power_dBm, Nominal_Rate_Mbps, Min_SNR_Req_dB)
ACTIONS = {
    0: {"name": "Standby", "p_tx_dbm": 0.0,  "rate_mbps": 0.0,  "snr_req_db": -99.0},
    1: {"name": "BPSK",    "p_tx_dbm": 10.0, "rate_mbps": 2.0,  "snr_req_db": 0.0},
    2: {"name": "QPSK",    "p_tx_dbm": 14.0, "rate_mbps": 6.0,  "snr_req_db": 6.0},
    3: {"name": "16-QAM",  "p_tx_dbm": 18.0, "rate_mbps": 16.0, "snr_req_db": 12.0},
    4: {"name": "64-QAM",  "p_tx_dbm": 22.0, "rate_mbps": 32.0, "snr_req_db": 18.0},
}

class CognitiveRadioEnv:
    def __init__(self, max_steps=50, random_seed=42):
        np.random.seed(random_seed)
        self.max_steps = max_steps
        self.state_dim = 5
        self.action_dim = len(ACTIONS)
        self.current_step = 0
        
        # State variables
        self.snr_db = 10.0
        self.queue_packets = 20.0
        self.interference = 0.2
        self.battery_pct = 100.0
        self.emergency_flag = 0.0

    def reset(self, emergency_flag=0.0):
        self.current_step = 0
        self.snr_db = float(np.random.uniform(2.0, 24.0))
        self.queue_packets = float(np.random.randint(15, 60))
        self.interference = float(np.random.uniform(0.1, 0.6))
        self.battery_pct = 100.0
        self.emergency_flag = float(emergency_flag)
        return self._get_obs()

    def _get_obs(self):
        return np.array([
            self.snr_db / 30.0,              # Normalized SNR [0, 1]
            self.queue_packets / 100.0,       # Normalized Buffer Queue [0, 1]
            self.interference,                # Channel Interference [0, 1]
            self.battery_pct / 100.0,         # Battery Percentage [0, 1]
            self.emergency_flag               # 1.0 for Emergency, 0.0 for Normal
        ], dtype=np.float32)

    def step(self, action):
        self.current_step += 1
        act = ACTIONS[action]
        
        # Calculate effective SNR with interference
        effective_snr = self.snr_db - (self.interference * 10.0)
        
        # Dynamic Packet Arrival
        incoming_packets = np.random.poisson(lam=8.0 if self.emergency_flag == 0 else 18.0)
        self.queue_packets += incoming_packets
        
        # Transmission Physics & Bit Error Rate (BER) threshold check
        throughput_delivered = 0.0
        packet_drops = 0.0
        energy_spent = 0.0
        
        if action == 0: # Standby
            energy_spent = 0.05
        else:
            p_watts = 10.0 ** ((act["p_tx_dbm"] - 30.0) / 10.0)
            energy_spent = p_watts * 2.0 # Battery drain factor
            
            # Check if channel SNR can support the modulation order
            if effective_snr >= act["snr_req_db"]:
                # Success: Deliver packets according to rate
                packets_sent = min(self.queue_packets, act["rate_mbps"])
                self.queue_packets -= packets_sent
                throughput_delivered = packets_sent
            else:
                # Fading outage / Packet corruption due to high BER
                packet_drops = min(self.queue_packets, act["rate_mbps"]) * 0.7
                self.queue_packets -= packet_drops
                throughput_delivered = 0.0
                
        # Buffer overflow penalty if queue exceeds capacity
        if self.queue_packets > 100.0:
            packet_drops += (self.queue_packets - 100.0)
            self.queue_packets = 100.0
            
        # Battery update
        self.battery_pct = max(0.0, self.battery_pct - energy_spent)
        
        # Reward Function Formulation (CLO Unit 3)
        # R = Throughput - 2.5 * Drops - 0.2 * Energy + Emergency Bonus
        reward = (throughput_delivered * 1.5) - (packet_drops * 2.5) - (energy_spent * 0.2)
        if self.emergency_flag == 1.0 and throughput_delivered > 0:
            reward += 5.0 # Priority reward bonus
            
        # Channel State Markov Transition (random walk channel fading)
        self.snr_db += np.random.normal(0, 2.5)
        self.snr_db = np.clip(self.snr_db, -5.0, 30.0)
        self.interference = np.clip(self.interference + np.random.normal(0, 0.05), 0.05, 0.95)
        
        done = (self.current_step >= self.max_steps) or (self.battery_pct <= 0.0)
        info = {
            "throughput": throughput_delivered,
            "drops": packet_drops,
            "queue": self.queue_packets,
            "action_name": act["name"]
        }
        return self._get_obs(), reward, done, info
