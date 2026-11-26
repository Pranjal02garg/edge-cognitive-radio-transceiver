"""
Interactive Web Simulation Dashboard for Cognitive Radio Transceiver
Runs a local web application on http://127.0.0.1:5050.
Enables real-time parameter tuning (distance, power, voice command)
with live I/Q constellation diagrams, spectrograms, and RL action feedback.
"""

import os
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from flask import Flask, render_template_string, request, jsonify

from unit5_rf_prediction.channel_models import RFChannelSimulator
from unit5_rf_prediction.snr_predictor import MLRFPredictor
from unit1_signal_classification.model import TinySignalCNN
from unit1_signal_classification.dataset_generator import generate_rf_signal_sample, MODULATION_CLASSES
from unit4_speech_analysis.audio_features import extract_mfcc
from unit4_speech_analysis.speech_dataset import synthesize_keyword_audio, KEYWORD_LABELS
from unit4_speech_analysis.kws_model import KeywordSpottingCNN
from unit3_rl_network_opt.dqn_agent import QNetwork
from unit3_rl_network_opt.wireless_env import ACTIONS
from simulate_trajectory import run_trajectory_simulation

app = Flask(__name__)

# Preload Models
device = torch.device("cpu")
rf_predictor = MLRFPredictor()
if os.path.exists("artifacts/unit5/rf_snr_predictor.pkl"):
    rf_predictor.load_model("artifacts/unit5/rf_snr_predictor.pkl")

kws_model = KeywordSpottingCNN(num_classes=len(KEYWORD_LABELS)).to(device)
if os.path.exists("artifacts/unit4/kws_model.pt"):
    kws_model.load_state_dict(torch.load("artifacts/unit4/kws_model.pt", map_location=device))
kws_model.eval()

tinyml_cnn = TinySignalCNN(num_classes=len(MODULATION_CLASSES)).to(device)
if os.path.exists("artifacts/unit1/tiny_1d_cnn.pt"):
    tinyml_cnn.load_state_dict(torch.load("artifacts/unit1/tiny_1d_cnn.pt", map_location=device))
tinyml_cnn.eval()

dqn_model = QNetwork(state_dim=5, action_dim=len(ACTIONS)).to(device)
if os.path.exists("artifacts/unit3/dqn_agent.pt"):
    dqn_model.load_state_dict(torch.load("artifacts/unit3/dqn_agent.pt", map_location=device))
dqn_model.eval()

channel_sim = RFChannelSimulator()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Tactical SDR Cognitive Transceiver // Telemetry & Link Controller</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; background: #090d16; color: #e2e8f0; margin: 0; padding: 18px; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { border-bottom: 1px solid #1e293b; padding-bottom: 12px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: center; }
        h1 { margin: 0; font-size: 16px; font-family: monospace; color: #f8fafc; letter-spacing: 0.05em; }
        .grid { display: grid; grid-template-columns: 340px 1fr; gap: 20px; }
        .card { background: #0f172a; border-radius: 8px; padding: 16px; border: 1px solid #1e293b; margin-bottom: 16px; }
        .card h2 { margin-top: 0; font-size: 12px; font-family: monospace; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; border-bottom: 1px solid #1e293b; padding-bottom: 6px; }
        .form-group { margin-bottom: 14px; }
        label { display: block; font-size: 11px; font-family: monospace; color: #94a3b8; margin-bottom: 4px; text-transform: uppercase; }
        select, input[type="range"], button { width: 100%; box-sizing: border-box; }
        select { background: #070b14; color: #f8fafc; border: 1px solid #334155; padding: 8px; border-radius: 4px; font-family: monospace; font-size: 12px; }
        .btn-primary { background: #0284c7; color: white; border: none; padding: 10px; border-radius: 4px; font-size: 12px; font-family: monospace; font-weight: bold; cursor: pointer; }
        .btn-primary:hover { background: #0369a1; }
        .btn-secondary { background: #1e293b; color: #38bdf8; border: 1px solid #334155; padding: 8px; border-radius: 4px; font-size: 11px; font-family: monospace; font-weight: bold; cursor: pointer; margin-top: 6px; }
        .telemetry-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; font-family: monospace; }
        .metric-box { background: #0f172a; border-radius: 6px; padding: 12px; border-left: 3px solid #38bdf8; border-top: 1px solid #1e293b; border-right: 1px solid #1e293b; border-bottom: 1px solid #1e293b; }
        .metric-label { font-size: 10px; color: #64748b; text-transform: uppercase; }
        .metric-val { font-size: 17px; font-weight: bold; margin-top: 3px; color: #f8fafc; }
        .plots-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
        .plot-box { background: #070b14; border-radius: 6px; padding: 10px; text-align: center; border: 1px solid #1e293b; }
        .plot-box img { max-width: 100%; border-radius: 4px; }
        .status-ok { color: #4ade80; font-weight: bold; }
        .status-danger { color: #f87171; font-weight: bold; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>TACTICAL SDR COGNITIVE TRANSCEIVER TELEMETRY</h1>
                <div style="font-size: 11px; font-family: monospace; color: #64748b; margin-top: 3px;">2.412 GHz | BW: 20 MHz | DSP CORE: INT8 ACCELERATED</div>
            </div>
            <div style="font-family: monospace; font-size: 11px; color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); padding: 3px 8px; border-radius: 4px; background: rgba(16, 185, 129, 0.1);">ONLINE // DUPLEX</div>
        </header>

        <div class="grid">
            <div>
                <div class="card">
                    <h2>UPLINK CONTROL CONSOLE</h2>
                    
                    <div class="form-group">
                        <label>PTT Voice Uplink Command:</label>
                        <select id="voiceCmd">
                            <option value="TRANSMIT" selected>TRANSMIT (Payload Stream)</option>
                            <option value="EMERGENCY">PRIORITY (Override Boost)</option>
                            <option value="STANDBY">STANDBY (Power Save Idle)</option>
                            <option value="SCAN">SPECTRUM (Band Sense)</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Range Vector: <span id="distVal" style="color:#38bdf8; font-weight:bold;">80</span> m</label>
                        <input type="range" id="distRange" min="10" max="350" value="80" oninput="document.getElementById('distVal').innerText=this.value">
                    </div>

                    <div class="form-group">
                        <label>RF Transmit Power: <span id="txVal" style="color:#38bdf8; font-weight:bold;">18</span> dBm</label>
                        <input type="range" id="txRange" min="10" max="23" value="18" oninput="document.getElementById('txVal').innerText=this.value">
                    </div>

                    <div class="form-group">
                        <label>Channel Propagation Model:</label>
                        <select id="envType">
                            <option value="nlos">Rayleigh Multipath (NLOS)</option>
                            <option value="los">Rician Free-Space (LOS)</option>
                        </select>
                    </div>

                    <button class="btn-primary" onclick="simulateStep()">EXECUTE TELEMETRY STEP</button>
                    <button class="btn-secondary" onclick="runTrajectory()">EXECUTE 25-STEP TRAJECTORY</button>
                </div>
            </div>

            <div>
                <div class="telemetry-grid">
                    <div class="metric-box">
                        <div class="metric-label">DECODED PTT</div>
                        <div class="metric-val" id="resVoice">-</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">PREDICTED SNR</div>
                        <div class="metric-val" id="resSNR">- dB</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">DEMODULATED MCS</div>
                        <div class="metric-val" id="resTiny">-</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">ACTIVE AMC RATE</div>
                        <div class="metric-val" id="resRL">-</div>
                    </div>
                </div>

                <div class="card" style="margin-bottom: 16px;">
                    <h2>PROTOCOL STATE & LINK MARGIN</h2>
                    <div id="statusBanner" style="font-size: 13px; font-family: monospace; padding: 10px; background: #070b14; border-radius: 4px; color: #94a3b8; border: 1px solid #1e293b;">
                        Awaiting execution command...
                    </div>
                </div>

                <div class="plots-grid">
                    <div class="plot-box">
                        <div style="font-size: 11px; font-family: monospace; color: #64748b; margin-bottom: 6px;">I/Q DEMODULATOR CONSTELLATION SCOPE</div>
                        <img id="iqPlot" src="" style="display:none; width: 100%; height: auto;">
                        <div id="iqPlaceholder" style="padding: 50px 0; color: #475569; font-family: monospace; font-size: 11px;">STANDBY</div>
                    </div>
                    <div class="plot-box">
                        <div style="font-size: 11px; font-family: monospace; color: #64748b; margin-bottom: 6px;">ACOUSTIC SPECTRAL WATERFALL</div>
                        <img id="mfccPlot" src="" style="display:none; width: 100%; height: auto;">
                        <div id="mfccPlaceholder" style="padding: 50px 0; color: #475569; font-family: monospace; font-size: 11px;">STANDBY</div>
                    </div>
                </div>

                <div id="trajectoryCard" class="card" style="margin-top: 16px; display: none;">
                    <h2>TRAJECTORY PROPAGATION TELEMETRY (25 STEPS)</h2>
                    <img id="trajPlot" src="" style="width: 100%; border-radius: 4px;">
                </div>
            </div>
        </div>
    </div>

    <script>
        async function simulateStep() {
            const voice = document.getElementById('voiceCmd').value;
            const dist = parseFloat(document.getElementById('distRange').value);
            const txPwr = parseFloat(document.getElementById('txRange').value);
            const isLos = document.getElementById('envType').value === 'los';

            const resp = await fetch('/api/step', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({voice_cmd: voice, distance_m: dist, tx_power_dbm: txPwr, is_los: isLos})
            });
            const data = await resp.json();

            document.getElementById('resVoice').innerText = data.detected_voice;
            document.getElementById('resSNR').innerText = data.pred_snr.toFixed(1) + ' dB';
            document.getElementById('resTiny').innerText = data.tinyml_mod;
            document.getElementById('resRL').innerText = data.rl_action;

            const banner = document.getElementById('statusBanner');
            if (data.status === 'SUCCESS') {
                banner.innerHTML = `<span class="status-ok">SYNC OK:</span> PHY Rate: ${data.throughput.toFixed(1)} Mbps. Link margin is positive. Zero frame errors.`;
            } else if (data.status === 'OUTAGE') {
                banner.innerHTML = `<span class="status-danger">FADING OUTAGE:</span> Margin depleted below modulation threshold (${data.req_snr} dB). Retransmission requested.`;
            } else {
                banner.innerHTML = `<span style="color:#94a3b8;">STANDBY STATE:</span> Carrier sense only. Power conservation active.`;
            }

            document.getElementById('iqPlaceholder').style.display = 'none';
            document.getElementById('iqPlot').src = 'data:image/png;base64,' + data.iq_plot;
            document.getElementById('iqPlot').style.display = 'block';

            document.getElementById('mfccPlaceholder').style.display = 'none';
            document.getElementById('mfccPlot').src = 'data:image/png;base64,' + data.mfcc_plot;
            document.getElementById('mfccPlot').style.display = 'block';
        }

        async function runTrajectory() {
            const banner = document.getElementById('statusBanner');
            banner.innerHTML = `<em>Executing 25-step spatial ray-tracing & channel simulation...</em>`;
            const resp = await fetch('/api/trajectory', { method: 'POST' });
            const data = await resp.json();
            
            document.getElementById('trajectoryCard').style.display = 'block';
            document.getElementById('trajPlot').src = 'data:image/png;base64,' + data.plot;
            banner.innerHTML = `<span class="status-ok">Trajectory complete:</span> 25-step time series analyzed below.`;
        }
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    cockpit_path = os.path.join(os.path.dirname(__file__), "visual_cockpit.html")
    if os.path.exists(cockpit_path):
        with open(cockpit_path, "r", encoding="utf-8") as f:
            return f.read()
    return render_template_string(HTML_TEMPLATE)

@app.route("/api/step", methods=["POST"])
def api_step():
    data = request.json or {}
    voice_cmd = data.get("voice_cmd", "TRANSMIT")
    dist = float(data.get("distance_m", 80.0))
    p_tx = float(data.get("tx_power_dbm", 18.0))
    is_los = bool(data.get("is_los", False))

    # 1. Speech Analysis (Unit 4)
    audio = synthesize_keyword_audio(voice_cmd, sample_rate=16000)
    mfcc, _ = extract_mfcc(audio, sample_rate=16000, num_cepstral=13)
    mfcc_pad = mfcc if mfcc.shape[0] >= 98 else np.vstack([mfcc, np.zeros((98 - mfcc.shape[0], 13))])
    mfcc_pad = mfcc_pad[:98, :]
    with torch.no_grad():
        kws_in = torch.tensor(mfcc_pad.T[np.newaxis, np.newaxis, :, :], dtype=torch.float32)
        det_idx = torch.argmax(kws_model(kws_in)).item()
    det_voice = KEYWORD_LABELS[det_idx]
    is_emer = 1.0 if det_voice == "EMERGENCY" else 0.0

    # 2. RF SNR Prediction (Unit 5)
    pred_snr = rf_predictor.predict_snr({
        "distance_m": dist, "tx_power_dbm": p_tx, "path_loss_exponent": 2.8 if is_los else 3.5,
        "humidity_pct": 60.0, "temperature_c": 26.0, "tx_antenna_gain_dbi": 3.0, "rx_antenna_gain_dbi": 2.15,
        "is_los": 1 if is_los else 0
    })

    # True Fading simulation
    p_rx, snr_true, _ = channel_sim.simulate_transmission(
        tx_power_dbm=p_tx + 3.0 + 2.15, distance_m=dist,
        ple=2.8 if is_los else 3.5, channel_type='rician' if is_los else 'rayleigh'
    )
    snr_true = float(np.squeeze(snr_true))

    # 3. TinyML Signal Classification (Unit 1 & 2)
    target_mod = "16QAM" if pred_snr > 15.0 else ("QPSK" if pred_snr > 6.0 else "BPSK")
    iq = generate_rf_signal_sample(target_mod, snr_db=snr_true, sample_len=128)
    with torch.no_grad():
        iq_in = torch.tensor(iq[np.newaxis, :, :], dtype=torch.float32)
        mod_idx = torch.argmax(tinyml_cnn(iq_in)).item()
    classified_mod = MODULATION_CLASSES[mod_idx]

    # 4. RL DQN Link Adaptation (Unit 3)
    rl_state = np.array([
        np.clip(pred_snr / 30.0, 0.0, 1.0), 0.45, 0.2, 0.85, is_emer
    ], dtype=np.float32)
    with torch.no_grad():
        act_idx = torch.argmax(dqn_model(torch.tensor(rl_state).unsqueeze(0))).item()
    act = ACTIONS[act_idx]

    # Outcome
    eff_snr = snr_true - 2.0
    if act_idx == 0:
        status = "STANDBY"
        throughput = 0.0
    elif eff_snr >= act["snr_req_db"]:
        status = "SUCCESS"
        throughput = act["rate_mbps"]
    else:
        status = "OUTAGE"
        throughput = 0.0

    # Generate Constellation Plot (Base64)
    fig, ax = plt.subplots(figsize=(4, 3.5), facecolor='#0f172a')
    ax.set_facecolor('#1e293b')
    ax.scatter(iq[0, :], iq[1, :], color='#38bdf8', alpha=0.8, edgecolors='none', s=25)
    ax.set_title(f"I/Q Constellation ({classified_mod})", color='white', fontsize=10)
    ax.set_xlabel('In-Phase (I)', color='#94a3b8', fontsize=8)
    ax.set_ylabel('Quadrature (Q)', color='#94a3b8', fontsize=8)
    ax.tick_params(colors='#94a3b8', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#334155')
    ax.grid(True, linestyle='--', color='#334155', alpha=0.5)
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png', dpi=100, facecolor=fig.get_facecolor())
    plt.close()
    buf.seek(0)
    iq_b64 = base64.b64encode(buf.read()).decode('utf-8')

    # Generate MFCC Spectrogram Plot (Base64)
    fig, ax = plt.subplots(figsize=(4, 3.5), facecolor='#0f172a')
    ax.set_facecolor('#1e293b')
    ax.imshow(mfcc_pad.T, aspect='auto', origin='lower', cmap='viridis')
    ax.set_title(f"MFCC: '{det_voice}'", color='white', fontsize=10)
    ax.set_xlabel('Time Frames', color='#94a3b8', fontsize=8)
    ax.set_ylabel('MFCC Coeffs', color='#94a3b8', fontsize=8)
    ax.tick_params(colors='#94a3b8', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#334155')
    buf2 = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf2, format='png', dpi=100, facecolor=fig.get_facecolor())
    plt.close()
    buf2.seek(0)
    mfcc_b64 = base64.b64encode(buf2.read()).decode('utf-8')

    return jsonify({
        "detected_voice": det_voice,
        "pred_snr": pred_snr,
        "true_snr": snr_true,
        "tinyml_mod": classified_mod,
        "rl_action": act["name"],
        "throughput": throughput,
        "req_snr": act["snr_req_db"],
        "status": status,
        "iq_plot": iq_b64,
        "mfcc_plot": mfcc_b64
    })

@app.route("/api/trajectory", methods=["POST"])
def api_trajectory():
    plot_file = run_trajectory_simulation(num_steps=25)
    with open(plot_file, "rb") as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    return jsonify({"plot": b64})

if __name__ == "__main__":
    print("\n[Simulator Web Server] Starting on http://127.0.0.1:5050 ...")
    app.run(host="127.0.0.1", port=5050, debug=False)
