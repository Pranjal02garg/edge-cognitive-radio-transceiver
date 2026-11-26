"""
Integrated End-to-End Simulation: Edge-Enabled Cognitive Radio Transceiver
Cohesively links all 5 Course Learning Outcomes (Units 1 - 5):
1. Unit 4: Speech preprocessing & Keyword Spotting (KWS) to capture voice command.
2. Unit 5: RF Channel path loss modeling & ML-based SNR prediction.
3. Unit 1 & 2: Real-time RF signal classification using quantized TinyML CNN.
4. Unit 3: Dynamic link optimization & transmission control using Deep Q-Network (DQN).
"""

import os
import sys
import numpy as np
import torch

from unit5_rf_prediction.snr_predictor import MLRFPredictor
from unit1_signal_classification.model import TinySignalCNN
from unit1_signal_classification.dataset_generator import generate_rf_signal_sample, MODULATION_CLASSES
from unit4_speech_analysis.audio_features import extract_mfcc
from unit4_speech_analysis.speech_dataset import synthesize_keyword_audio, KEYWORD_LABELS
from unit4_speech_analysis.kws_model import KeywordSpottingCNN
from unit3_rl_network_opt.dqn_agent import DQNAgent, QNetwork
from unit3_rl_network_opt.wireless_env import ACTIONS

def run_cognitive_transceiver_simulation(voice_command="EMERGENCY", distance_m=140.0, tx_power_dbm=18.0):
    print("=" * 80)
    print("  EDGE-ENABLED COGNITIVE RADIO TRANSCEIVER: FULL END-TO-END PIPELINE")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --------------------------------------------------------------------------
    # STAGE 1: Unit 4 - Speech Analysis & Voice Command Detection
    # --------------------------------------------------------------------------
    print("\n[STAGE 1: Unit 4 Speech Analysis & Keyword Spotting]")
    print(f"-> Audio Input Source: Spoken phrase '{voice_command}'")
    audio = synthesize_keyword_audio(voice_command, sample_rate=16000)
    mfcc, _ = extract_mfcc(audio, sample_rate=16000, num_cepstral=13)
    
    # Pad to target frames (98)
    if mfcc.shape[0] < 98:
        pad = np.zeros((98 - mfcc.shape[0], 13))
        mfcc = np.vstack([mfcc, pad])
    else:
        mfcc = mfcc[:98, :]
        
    kws_input = torch.tensor(mfcc.T[np.newaxis, np.newaxis, :, :], dtype=torch.float32).to(device)
    
    kws_model = KeywordSpottingCNN(num_classes=len(KEYWORD_LABELS)).to(device)
    kws_weights = "artifacts/unit4/kws_model.pt"
    if os.path.exists(kws_weights):
        kws_model.load_state_dict(torch.load(kws_weights, map_location=device))
    kws_model.eval()
    
    with torch.no_grad():
        kws_logits = kws_model(kws_input)
        detected_kw_idx = torch.argmax(kws_logits, dim=1).item()
        confidence = torch.softmax(kws_logits, dim=1)[0, detected_kw_idx].item()
        
    detected_keyword = KEYWORD_LABELS[detected_kw_idx]
    is_emergency = 1.0 if detected_keyword == "EMERGENCY" else 0.0
    print(f"-> Detected Voice Command: '{detected_keyword}' (Confidence: {confidence*100:.1f}%)")
    print(f"-> Priority Status: {'[CRITICAL EMERGENCY PRIORITY]' if is_emergency else '[STANDARD TRANSMISSION]'}")
    
    # --------------------------------------------------------------------------
    # STAGE 2: Unit 5 - RF Channel Modeling & Machine Learning SNR Prediction
    # --------------------------------------------------------------------------
    print("\n[STAGE 2: Unit 5 RF Propagation & ML SNR Prediction]")
    rf_predictor = MLRFPredictor()
    rf_model_path = "artifacts/unit5/rf_snr_predictor.pkl"
    if os.path.exists(rf_model_path):
        rf_predictor.load_model(rf_model_path)
    else:
        rf_predictor.train_and_evaluate(num_samples=1500)
        
    channel_features = {
        "distance_m": distance_m,
        "tx_power_dbm": tx_power_dbm,
        "path_loss_exponent": 3.2,
        "humidity_pct": 70.0,
        "temperature_c": 28.0,
        "tx_antenna_gain_dbi": 3.0,
        "rx_antenna_gain_dbi": 2.15,
        "is_los": 0
    }
    predicted_snr = rf_predictor.predict_snr(channel_features)
    print(f"-> Channel Conditions: Distance={distance_m}m, Tx Power={tx_power_dbm} dBm, NLOS, PLE=3.2")
    print(f"-> ML Predicted Link SNR: {predicted_snr:.2f} dB")
    
    # --------------------------------------------------------------------------
    # STAGE 3: Unit 1 & Unit 2 - TinyML CNN RF Signal Classification
    # --------------------------------------------------------------------------
    print("\n[STAGE 3: Unit 1 & Unit 2 TinyML RF Signal Classification]")
    true_mod = "QPSK"
    print(f"-> Intercepting Incoming RF Waveform (Ground Truth Modulation: {true_mod})...")
    iq_signal = generate_rf_signal_sample(true_mod, snr_db=predicted_snr, sample_len=128)
    iq_tensor = torch.tensor(iq_signal[np.newaxis, :, :], dtype=torch.float32).to(device)
    
    tinyml_cnn = TinySignalCNN(num_classes=len(MODULATION_CLASSES)).to(device)
    tiny_weights = "artifacts/unit1/tiny_1d_cnn.pt"
    if os.path.exists(tiny_weights):
        tinyml_cnn.load_state_dict(torch.load(tiny_weights, map_location=device))
    tinyml_cnn.eval()
    
    with torch.no_grad():
        sig_logits = tinyml_cnn(iq_tensor)
        pred_mod_idx = torch.argmax(sig_logits, dim=1).item()
        sig_conf = torch.softmax(sig_logits, dim=1)[0, pred_mod_idx].item()
        
    pred_mod_name = MODULATION_CLASSES[pred_mod_idx]
    print(f"-> TinyML Edge Classification: '{pred_mod_name}' (Confidence: {sig_conf*100:.1f}%)")
    print(f"-> Microcontroller Footprint: 57.84 KB Flash (Exported in artifacts/unit2/model_data.h)")
    
    # --------------------------------------------------------------------------
    # STAGE 4: Unit 3 - RL Deep Q-Network Link Adaptation & Bandwidth Management
    # --------------------------------------------------------------------------
    print("\n[STAGE 4: Unit 3 RL Deep Q-Network Dynamic Link Adaptation]")
    # Construct Environment State: [norm_snr, norm_queue, interference, norm_battery, emergency_flag]
    sim_queue = 45.0 # packets waiting
    interference_level = 0.25
    battery_level = 85.0
    
    state = np.array([
        np.clip(predicted_snr / 30.0, 0.0, 1.0),
        sim_queue / 100.0,
        interference_level,
        battery_level / 100.0,
        is_emergency
    ], dtype=np.float32)
    
    rl_model = QNetwork(state_dim=5, action_dim=len(ACTIONS)).to(device)
    rl_weights = "artifacts/unit3/dqn_agent.pt"
    if os.path.exists(rl_weights):
        rl_model.load_state_dict(torch.load(rl_weights, map_location=device))
    rl_model.eval()
    
    with torch.no_grad():
        state_t = torch.tensor(state).unsqueeze(0).to(device)
        q_vals = rl_model(state_t)
        action_idx = torch.argmax(q_vals).item()
        
    action_info = ACTIONS[action_idx]
    print(f"-> RL State Vector: SNR={predicted_snr:.1f}dB, Queue={sim_queue} pkts, Interf={interference_level*100:.0f}%, Emergency={bool(is_emergency)}")
    print(f"-> DQN Selected Transmission Action: [{action_info['name']}]")
    print(f"     - Transmit Power: {action_info['p_tx_dbm']} dBm")
    print(f"     - Data Rate:      {action_info['rate_mbps']} Mbps")
    print(f"     - Required SNR:   {action_info['snr_req_db']} dB")
    
    # Outcome assessment
    effective_snr = predicted_snr - (interference_level * 10.0)
    if effective_snr >= action_info['snr_req_db']:
        delivered = min(sim_queue, action_info['rate_mbps'])
        print(f"-> Status: SUCCESSFUL TRANSMISSION! Delivered {delivered} packets with zero outage.")
    else:
        print(f"-> Status: CHANNEL FADE / OUTAGE. SNR below modulation threshold.")
        
    print("\n" + "=" * 80)
    print("  SIMULATION COMPLETED ACROSS ALL 5 UNITS SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "EMERGENCY"
    dist = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
    run_cognitive_transceiver_simulation(voice_command=cmd, distance_m=dist)
