"""
Dynamic Multi-Step Trajectory Simulator: Cognitive Radio IoT Node
Simulates a mobile transceiver moving over time through fluctuating RF environments:
- Variable distance, path loss, and Rayleigh/Rician fading over 25 time steps.
- Dynamic voice command interrupts ("STANDBY", "TRANSMIT", "EMERGENCY", "SCAN").
- Closed-loop RL decision making adapting to changing channel SNR.
- Generates a 4-panel visual dashboard saved to artifacts/simulation_trajectory_dashboard.png.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from unit5_rf_prediction.channel_models import RFChannelSimulator
from unit5_rf_prediction.snr_predictor import MLRFPredictor
from unit1_signal_classification.model import TinySignalCNN
from unit1_signal_classification.dataset_generator import generate_rf_signal_sample, MODULATION_CLASSES
from unit4_speech_analysis.audio_features import extract_mfcc
from unit4_speech_analysis.speech_dataset import synthesize_keyword_audio, KEYWORD_LABELS
from unit4_speech_analysis.kws_model import KeywordSpottingCNN
from unit3_rl_network_opt.dqn_agent import QNetwork
from unit3_rl_network_opt.wireless_env import ACTIONS

def run_trajectory_simulation(num_steps=25, output_dir="artifacts"):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "=" * 95)
    print("      DYNAMIC COGNITIVE RADIO NODE TRAJECTORY SIMULATION (25 TIME STEPS)")
    print("=" * 95)
    
    # Load Models
    rf_predictor = MLRFPredictor()
    rf_predictor.load_model("artifacts/unit5/rf_snr_predictor.pkl")
    
    kws_model = KeywordSpottingCNN(num_classes=len(KEYWORD_LABELS)).to(device)
    kws_model.load_state_dict(torch.load("artifacts/unit4/kws_model.pt", map_location=device))
    kws_model.eval()
    
    tinyml_cnn = TinySignalCNN(num_classes=len(MODULATION_CLASSES)).to(device)
    tinyml_cnn.load_state_dict(torch.load("artifacts/unit1/tiny_1d_cnn.pt", map_location=device))
    tinyml_cnn.eval()
    
    dqn_model = QNetwork(state_dim=5, action_dim=len(ACTIONS)).to(device)
    dqn_model.load_state_dict(torch.load("artifacts/unit3/dqn_agent.pt", map_location=device))
    dqn_model.eval()
    
    channel_sim = RFChannelSimulator()
    
    # Simulation Time series logs
    steps = np.arange(1, num_steps + 1)
    # Mobile node moves away then turns back
    distances = 30.0 + 8.0 * steps + 15.0 * np.sin(steps / 3.0)
    tx_powers = np.ones(num_steps) * 18.0
    
    # Event triggers for voice commands
    voice_schedule = {
        1: "STANDBY",
        4: "TRANSMIT",
        11: "EMERGENCY", # Node encounters urgent hazard / obstruction
        18: "TRANSMIT",
        22: "SCAN"
    }
    
    current_voice = "STANDBY"
    queue_backlog = 20.0
    battery_level = 100.0
    
    # Metrics tracking arrays
    log_snr_pred = []
    log_snr_true = []
    log_voice_cmd = []
    log_mod_selected = []
    log_throughput = []
    log_queue = []
    log_drops = []
    log_tiny_acc = []
    
    print(f"{'Step':<5} | {'Dist(m)':<7} | {'Voice Cmd':<11} | {'Pred SNR':<9} | {'True SNR':<9} | {'TinyML IQ':<9} | {'RL Action':<10} | {'Throughput':<10} | {'Status'}")
    print("-" * 95)
    
    for t in range(num_steps):
        step_num = t + 1
        d = distances[t]
        p_tx = tx_powers[t]
        
        # 1. Voice Command Trigger & KWS Detection
        if step_num in voice_schedule:
            current_voice = voice_schedule[step_num]
            
        audio = synthesize_keyword_audio(current_voice, sample_rate=16000)
        mfcc, _ = extract_mfcc(audio, sample_rate=16000, num_cepstral=13)
        if mfcc.shape[0] < 98:
            mfcc = np.vstack([mfcc, np.zeros((98 - mfcc.shape[0], 13))])
        else:
            mfcc = mfcc[:98, :]
            
        kws_in = torch.tensor(mfcc.T[np.newaxis, np.newaxis, :, :], dtype=torch.float32).to(device)
        with torch.no_grad():
            detected_kw = KEYWORD_LABELS[torch.argmax(kws_model(kws_in)).item()]
        is_emergency = 1.0 if detected_kw == "EMERGENCY" else 0.0
        
        # 2. Channel Physics & ML SNR Prediction
        is_los = 1 if d < 80.0 else 0
        p_rx_true, snr_true, _ = channel_sim.simulate_transmission(
            tx_power_dbm=p_tx + 3.0 + 2.15,
            distance_m=d,
            ple=2.8 if is_los else 3.5,
            channel_type='rician' if is_los else 'rayleigh'
        )
        snr_true = float(np.squeeze(snr_true))
        
        pred_snr = rf_predictor.predict_snr({
            "distance_m": d, "tx_power_dbm": p_tx, "path_loss_exponent": 3.4,
            "humidity_pct": 60.0, "temperature_c": 26.0,
            "tx_antenna_gain_dbi": 3.0, "rx_antenna_gain_dbi": 2.15, "is_los": is_los
        })
        
        # 3. TinyML Modulation Classification
        target_mod = "QPSK" if snr_true > 10.0 else "BPSK"
        iq_sample = generate_rf_signal_sample(target_mod, snr_db=snr_true)
        with torch.no_grad():
            iq_in = torch.tensor(iq_sample[np.newaxis, :, :], dtype=torch.float32).to(device)
            classified_mod = MODULATION_CLASSES[torch.argmax(tinyml_cnn(iq_in)).item()]
        tiny_correct = (classified_mod == target_mod)
        
        # 4. RL DQN Link Adaptation Decision
        new_packets = 18.0 if is_emergency else 8.0
        queue_backlog += new_packets
        interference = 0.2
        
        rl_state = np.array([
            np.clip(pred_snr / 30.0, 0.0, 1.0),
            np.clip(queue_backlog / 100.0, 0.0, 1.0),
            interference,
            battery_level / 100.0,
            is_emergency
        ], dtype=np.float32)
        
        with torch.no_grad():
            action_idx = torch.argmax(dqn_model(torch.tensor(rl_state).unsqueeze(0).to(device))).item()
        act = ACTIONS[action_idx]
        
        # Throughput and drop calculation
        eff_snr = snr_true - (interference * 10.0)
        tp = 0.0
        drops = 0.0
        if action_idx > 0:
            if eff_snr >= act["snr_req_db"]:
                tp = min(queue_backlog, act["rate_mbps"])
                queue_backlog -= tp
                status_str = "OK (Transmitted)"
            else:
                drops = min(queue_backlog, act["rate_mbps"]) * 0.5
                queue_backlog -= drops
                status_str = "OUTAGE (Faded)"
        else:
            status_str = "STANDBY (Idle)"
            
        battery_level = max(0.0, battery_level - (0.5 if action_idx > 0 else 0.05))
        
        # Log values
        log_snr_pred.append(pred_snr)
        log_snr_true.append(snr_true)
        log_voice_cmd.append(detected_kw)
        log_mod_selected.append(act["name"])
        log_throughput.append(tp)
        log_queue.append(queue_backlog)
        log_drops.append(drops)
        log_tiny_acc.append(1 if tiny_correct else 0)
        
        print(f"{step_num:<5} | {d:<7.1f} | {detected_kw:<11} | {pred_snr:<9.2f} | {snr_true:<9.2f} | {classified_mod:<9} | {act['name']:<10} | {tp:<10.1f} | {status_str}")

    print("=" * 95)
    
    # --------------------------------------------------------------------------
    # Generate 4-Panel Trajectory Simulation Dashboard
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    
    # Panel 1: Mobility & Channel SNR Dynamics
    axes[0].plot(steps, log_snr_true, 'o-', color='#e74c3c', label='True Channel SNR (with fast Rayleigh fading)', lw=2)
    axes[0].plot(steps, log_snr_pred, 's--', color='#2980b9', label='ML Predicted SNR (Unit 5)', lw=2)
    axes[0].axhline(y=12.0, color='gray', linestyle=':', label='16-QAM Threshold (12 dB)')
    axes[0].axhline(y=6.0, color='black', linestyle=':', label='QPSK Threshold (6 dB)')
    axes[0].set_ylabel('SNR (dB)', fontsize=11)
    axes[0].set_title('1. Dynamic RF Propagation: Path Loss & Fast Fading vs ML SNR Prediction', fontsize=12, fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend(loc='upper right', fontsize=9)
    
    # Panel 2: Spoken Voice Commands & Priority
    colors = {'STANDBY': '#95a5a6', 'TRANSMIT': '#3498db', 'EMERGENCY': '#e74c3c', 'SCAN': '#9b59b6'}
    for idx, (s, kw) in enumerate(zip(steps, log_voice_cmd)):
        axes[1].scatter(s, 1, color=colors.get(kw, 'blue'), s=160, zorder=3)
        if idx % 2 == 0 or kw == "EMERGENCY":
            axes[1].text(s, 1.15, kw, ha='center', fontsize=8, fontweight='bold', color=colors.get(kw, 'blue'))
    axes[1].set_ylim([0.7, 1.4])
    axes[1].set_yticks([])
    axes[1].set_ylabel('Command Trigger', fontsize=11)
    axes[1].set_title('2. Unit 4: Spoken Voice Commands & Keyword Spotting Triggers', fontsize=12, fontweight='bold')
    axes[1].grid(True, linestyle='--', alpha=0.3)
    
    # Panel 3: RL Dynamic Link Adaptation
    action_map = {"Standby": 0, "BPSK": 1, "QPSK": 2, "16-QAM": 3, "64-QAM": 4}
    act_indices = [action_map.get(m, 0) for m in log_mod_selected]
    axes[2].step(steps, act_indices, where='mid', color='#8e44ad', lw=2.5, label='DQN Transmission Action')
    axes[2].set_yticks([0, 1, 2, 3, 4])
    axes[2].set_yticklabels(["Standby\n(0 dBm)", "BPSK\n(10 dBm)", "QPSK\n(14 dBm)", "16-QAM\n(18 dBm)", "64-QAM\n(22 dBm)"], fontsize=8)
    axes[2].set_ylabel('Selected Mode', fontsize=11)
    axes[2].set_title('3. Unit 3: Dynamic Link Adaptation Policy (RL Decision)', fontsize=12, fontweight='bold')
    axes[2].grid(True, linestyle='--', alpha=0.5)
    
    # Panel 4: Throughput & Queue Backlog
    axes[3].bar(steps - 0.2, log_throughput, width=0.4, color='#27ae60', label='Delivered Throughput (pkts/step)')
    axes[3].plot(steps, log_queue, 'd-', color='#d35400', label='Buffer Queue Backlog', lw=2)
    axes[3].set_xlabel('Simulation Time Step', fontsize=11)
    axes[3].set_ylabel('Packets', fontsize=11)
    axes[3].set_title('4. End-to-End Performance: Delivered Throughput vs Buffer Backlog', fontsize=12, fontweight='bold')
    axes[3].grid(True, linestyle='--', alpha=0.5)
    axes[3].legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, "simulation_trajectory_dashboard.png")
    plt.savefig(plot_file, dpi=160)
    plt.close()
    
    print(f"\n[Simulation Complete] Full Trajectory Dashboard Plot saved to: {plot_file}")
    return plot_file

if __name__ == "__main__":
    run_trajectory_simulation()
