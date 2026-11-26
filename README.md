# Tactical Cognitive Radio Transceiver with Edge TinyML & Deep Reinforcement Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![SDR: INT8 Optimized](https://img.shields.io/badge/TinyML-57KB%20Flash-success.svg)](artifacts/unit2/model_data.h)

An end-to-end, closed-loop **Software-Defined Cognitive Radio (SDR) Transceiver System** integrating **Convolutional Neural Networks (CNN)**, **Ultra-Low-Power TinyML Edge Optimization (INT8)**, **Deep Reinforcement Learning (DQN)** for dynamic link adaptation, **Acoustic Keyword Spotting (MFCC)**, and **Machine Learning RF Channel Modeling**.

The system autonomously senses RF channel conditions, predicts received Signal-to-Noise Ratio (SNR) through fading channels, classifies complex In-Phase/Quadrature (I/Q) modulation formats on an embedded footprint, and dynamically adapts transmission power and Modulation & Coding Scheme (MCS) via reinforcement learning to maximize throughput while preventing packet drop outages.

---

## 📑 Table of Contents
1. [System Architecture](#-system-architecture)
2. [Subsystem Deep-Dives & Theoretical Formulation](#-subsystem-deep-dives--theoretical-formulation)
   - [1. RF Channel Propagation & SNR Prediction](#1-rf-channel-propagation--snr-prediction)
   - [2. CNN RF Modulation Classification](#2-cnn-rf-modulation-classification)
   - [3. Edge AI & TinyML Optimization (Quantization & MCU Export)](#3-edge-ai--tinyml-optimization-quantization--mcu-export)
   - [4. Autonomous Link Adaptation via Deep Q-Networks (DQN)](#4-autonomous-link-adaptation-via-deep-q-networks-dqn)
   - [5. Tactical Acoustic PTT Command Processing](#5-tactical-acoustic-ptt-command-processing)
3. [Full Multi-Step Trajectory Simulation](#-full-multi-step-trajectory-simulation)
4. [Interactive Mission Control Console](#-interactive-mission-control-console)
5. [Complete Command Reference & Reproducibility Guide](#-complete-command-reference--reproducibility-guide)
6. [Microcontroller Hardware Deployment Guide (ESP32 / STM32)](#-microcontroller-hardware-deployment-guide-esp32--stm32)
7. [Repository Structure](#-repository-structure)

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph S1["1. Tactical Acoustic PTT Interface"]
        VoiceIn["Acoustic Voice Command ('TRANSMIT', 'PRIORITY', 'STANDBY')"] --> PreProc["Pre-Emphasis, Framing (25ms), Hamming Window"]
        PreProc --> MelBank["26 Mel-Filterbanks & 13-Coeff MFCC Extraction"]
        MelBank --> KWS["2D-CNN Keyword Spotter"]
        KWS --> PriorityState["Decoded Intent & Priority Level"]
    end

    subgraph S2["2. Propagation Channel & CSI Forecaster"]
        EnvSensors["Distance, PLE, Shadowing, Antenna Gain, LOS/NLOS"] --> FadingSim["Rayleigh / Rician Multipath Fading Model"]
        FadingSim --> MLRegressor["Gradient Boosting Regressor (R² = 0.924)"]
        MLRegressor --> PredSNR["Predicted Link SNR (dB)"]
    end

    subgraph S3["3. Embedded Edge Demodulator & Classifier"]
        AntennaIQ["Raw Baseband I/Q Signal Samples (2 x 128)"] --> TinyCNN["INT8 Quantized TinyML 1D-CNN (57 KB Flash)"]
        TinyCNN --> DemodResult["Modulation Format (BPSK, QPSK, 16QAM, 64QAM)"]
    end

    subgraph S4["4. Closed-Loop Link Adaptation (RL Engine)"]
        StateVector["State: [Predicted SNR, Queue Backlog, Interference, Battery, Priority]"] --> DQNAgent["Deep Q-Network (DQN) Policy Network"]
        PriorityState -.-> StateVector
        PredSNR -.-> StateVector
        DQNAgent --> ActionDecision["Select MCS Index (MCS-0 to MCS-4) & Transmit Power"]
        ActionDecision --> RFTransmitter["Execute Adaptive Transmission: Zero Outage / Max Rate"]
    end
```

---

## 🔬 Subsystem Deep-Dives & Theoretical Formulation

### 1. RF Channel Propagation & SNR Prediction

The radio frequency propagation environment models real-world wireless channel physics:
* **Log-Distance Path Loss with Shadowing:**
  $$\text{PL}(d) = \text{PL}(d_0) + 10 \cdot n \cdot \log_{10}\left(\frac{d}{d_0}\right) + X_\sigma$$
  where $n$ is the Path Loss Exponent (PLE: 2.5–3.5) and $X_\sigma \sim \mathcal{N}(0, \sigma^2)$ models log-normal shadow fading.
* **Fast Multipath Fading:** Simulates Rayleigh fading for Non-Line-Of-Sight (NLOS) channels and Rician fading ($K = 8\text{ dB}$) for Line-Of-Sight (LOS) conditions.
* **Thermal Noise Floor:** $N_0 = k_B \cdot T \cdot B \cdot \text{NF} = -101.0\text{ dBm}$ ($B = 20\text{ MHz}, \text{NF} = 5\text{ dB}$).

Four regression algorithms were evaluated to predict received SNR:
1. **Linear Regression** (Baseline)
2. **Support Vector Regression (SVR)** with RBF Kernel
3. **Random Forest Regressor** ($N = 100$)
4. **Gradient Boosting Regressor** ($N = 100$, learning rate $= 0.1$)

#### **Evaluation Metrics & Results:**
| Regressor Model | RMSE (dB) | MAE (dB) | $R^2$ Score | Ranking |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | **5.888 dB** | **4.746 dB** | **0.9240** | **Champion Model** |
| **Random Forest** | 6.235 dB | 4.983 dB | 0.9148 | Runner-up |
| **Support Vector Regression (SVR)** | 6.635 dB | 5.065 dB | 0.9035 | Strong Non-linear Baseline |
| **Linear Regression** | 8.021 dB | 6.096 dB | 0.8590 | Linear Baseline |

![RF Models Comparison](artifacts/unit5/rf_models_comparison.png)

---

### 2. CNN RF Modulation Classification

The demodulator classifies 8 distinct digital modulation schemes from complex In-Phase ($I$) and Quadrature ($Q$) baseband time-series:
* **Classes:** BPSK, QPSK, 8PSK, 16QAM, 64QAM, BFSK, CPFSK, PAM4.
* **Input Shape:** $2 \times 128$ (Channel 0: In-phase $I$, Channel 1: Quadrature $Q$).
* **Channel Impairments:** Pulse shaping (Root-Raised Cosine), carrier frequency offsets, phase jitter, and AWGN across SNR levels from $-10\text{ dB}$ to $+20\text{ dB}$.

#### **Architecture Comparison:**
* **Standard 1D-CNN (Teacher):** 3 Conv1D layers (64, 128, 128 filters) + BatchNorm + MaxPool1d + Dropout(0.3) + Dense(128) + Dense(8) $\rightarrow$ **355,016 parameters**.
* **TinyML 1D-CNN (Student):** Lightweight strided Conv1D (32, 48, 64 filters) + AdaptiveAvgPool1d + Linear(8) $\rightarrow$ **14,808 parameters** (**95.8% reduction**).

![Accuracy vs SNR](artifacts/unit1/rf_accuracy_vs_snr.png)
![Confusion Matrix](artifacts/unit1/rf_confusion_matrix.png)

---

### 3. Edge AI & TinyML Optimization (Quantization & MCU Export)

To enable real-time inference on resource-constrained microcontrollers (ESP32, STM32, ARM Cortex-M), three optimization techniques were implemented:
1. **L1-Norm Unstructured Weight Pruning:** Enforces 40% sparsity across all convolutional and dense layer weights.
2. **Post-Training Dynamic INT8 Quantization:** Quantizes FP32 weights to 8-bit integers via QNNPACK.
3. **C Header Export (`model_data.h`):** Converts all trained layer weights, biases, and normalization constants into static C arrays for direct compilation in firmware.

#### **Edge Benchmark Results:**
| Model Variant | Parameter Count | Flash / Storage (KB) | Inference Latency (ms) | Target Platform |
| :--- | :---: | :---: | :---: | :--- |
| **Standard FP32 (Teacher)** | 355,016 | 1,397.3 KB | 0.171 ms | Edge Server / Linux Gateway |
| **Pruned 40% (Sparse FP32)** | 355,016 | 1,397.3 KB | 0.173 ms | Edge Compute / Jetson Nano |
| **TinyML Student FP32** | 14,808 | 61.4 KB | 0.063 ms | Raspberry Pi / Linux SBC |
| **TinyML INT8 Quantized** | **14,288** | **57.84 KB** | **0.089 ms** | **ESP32 / STM32 / Cortex-M4** |

![TinyML Benchmark](artifacts/unit2/tinyml_benchmark_comparison.png)

---

### 4. Autonomous Link Adaptation via Deep Q-Networks (DQN)

Formulated as a Markov Decision Process (MDP) for dynamic link adaptation:
* **State Space $S_t \in \mathbb{R}^5$:**
  $$S_t = \left[ \frac{\text{SNR}_{\text{pred}}}{30.0},\, \frac{\text{Queue}}{100.0},\, \text{Interference},\, \frac{\text{Battery}}{100.0},\, \text{EmergencyFlag} \right]$$
* **Action Space $A_t \in \{0, 1, 2, 3, 4\}$:**
  * `MCS-0 (Standby)`: 0 dBm Tx, 0.0 Mbps, Power-save mode.
  * `MCS-1 (BPSK)`: 10 dBm Tx, 2.0 Mbps, SNR req: $\ge 0\text{ dB}$.
  * `MCS-2 (QPSK)`: 14 dBm Tx, 6.0 Mbps, SNR req: $\ge 6\text{ dB}$.
  * `MCS-3 (16-QAM)`: 18 dBm Tx, 16.0 Mbps, SNR req: $\ge 12\text{ dB}$.
  * `MCS-4 (64-QAM)`: 22 dBm Tx, 32.0 Mbps, SNR req: $\ge 18\text{ dB}$.
* **Reward Function:**
  $$R_t = 1.5 \cdot \text{Throughput} - 2.5 \cdot \text{PacketDrops} - 0.2 \cdot P_{\text{tx}} + 5.0 \cdot \mathbb{I}_{[\text{Priority}]}$$

The DQN policy agent utilizes Experience Replay ($\mathcal{D} = 10,000$ transitions) and a periodic Target Network ($\tau = 100$ steps) to stabilize training, outperforming the tabular Q-learning baseline.

![RL Convergence](artifacts/unit3/rl_convergence_rewards.png)

---

### 5. Tactical Acoustic PTT Command Processing

Processes acoustic voice commands through an audio DSP pipeline:
* **Preprocessing:** Pre-emphasis filter ($\alpha = 0.97$), Framing ($25\text{ ms}$ window, $10\text{ ms}$ hop), Hamming windowing.
* **Feature Extraction:** 26 triangular Mel-filterbanks, Log power spectrum, Discrete Cosine Transform (DCT) $\rightarrow$ **13-coefficient MFCC feature map** ($13 \times 98$ frames).
* **2D-CNN Classifier:** Conv2D $\rightarrow$ BatchNorm $\rightarrow$ MaxPool2D $\rightarrow$ Dropout $\rightarrow$ Softmax over 5 vocabulary classes:
  * `"TRANSMIT"`, `"EMERGENCY"`, `"STANDBY"`, `"SCAN"`, `"BACKGROUND"`.
* **Accuracy:** **100.0%** classification accuracy on test evaluation split.

![Speech Spectrogram & MFCC](artifacts/unit4/speech_spectrogram_mfcc.png)
![KWS Confusion Matrix](artifacts/unit4/speech_kws_confusion_matrix.png)

---

## 📈 Full Multi-Step Trajectory Simulation

To demonstrate closed-loop dynamics, `simulate_trajectory.py` models a mobile transceiver traversing a 25-step path through varying distances, physical obstacles, and Rayleigh fading nulls:

```text
Step  | Dist(m) | Voice Cmd   | Pred SNR  | True SNR  | TinyML IQ | RL Action  | Throughput | Status
-------------------------------------------------------------------------------------------------------
1     | 42.9    | STANDBY     | 22.44     | 25.35     | QPSK      | 16-QAM     | 16.0       | OK (Transmitted)
4     | 76.6    | TRANSMIT    | 14.27     | 33.81     | QPSK      | QPSK       | 6.0        | OK (Transmitted)
10    | 107.1   | TRANSMIT    | 9.11      | 1.73      | BFSK      | QPSK       | 0.0        | OUTAGE (Faded)
11    | 110.5   | EMERGENCY   | 9.11      | 3.04      | BPSK      | 16-QAM     | 0.0        | OUTAGE (Faded)
12    | 114.6   | EMERGENCY   | 5.43      | 12.81     | QPSK      | Standby    | 0.0        | STANDBY (Idle)
```

The resulting 4-panel dashboard records the real-time interaction between channel fading, ML predictions, voice overrides, and RL modulation selection:

![Simulation Trajectory Dashboard](artifacts/simulation_trajectory_dashboard.png)

---

## 🖥️ Interactive Mission Control Console

A real-time, browser-based ground station telemetry interface (`visual_cockpit.html` & `web_simulator.py`) provides live visualization at **60 FPS** with zero external dependencies:

* **2D Vector Ray-Tracing Arena:** Live spatial coordinates, transmitter/receiver mobility vector, and building shadowing profile.
* **I/Q Demodulator Scope:** Real-time symbol scatter plot with EVM (% RMS) and constellation clustering.
* **Acoustic Spectral Waterfall:** 16 kHz baseband time-frequency spectrogram showing vocal tract formants during PTT transmission.
* **Channel State Information (CSI) Scope:** Real-time Rayleigh multipath fading envelope, path loss, and link margin gauges.
* **Adaptive Modulation & Coding (AMC) Engine:** Closed-loop policy dynamically switching between MCS-0 (Standby) through MCS-4 (64-QAM).

---

## 🚀 Complete Command Reference & Reproducibility Guide

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/Pranjal02garg/edge-cognitive-radio-transceiver.git
cd edge-cognitive-radio-transceiver

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### 2. Launch the Interactive Mission Control Dashboard

```bash
# Start the web simulator server
python web_simulator.py
```
Open **[http://127.0.0.1:5050](http://127.0.0.1:5050)** in your browser.

*(Alternatively, open the standalone dashboard directly in any browser: `open visual_cockpit.html`)*

### 3. Run the 25-Step Trajectory Mobility Simulation

```bash
python simulate_trajectory.py
```
*Generates the step-by-step progress table and saves `artifacts/simulation_trajectory_dashboard.png`.*

### 4. Run the Integrated End-to-End Pipeline (Snapshot Mode)

```bash
# Emergency priority command at 95 meters
python main_pipeline.py EMERGENCY 95.0

# Standard payload transmission at 50 meters
python main_pipeline.py TRANSMIT 50.0
```

### 5. Execute Individual Subsystem Training & Benchmarks

```bash
# Subsystem 1: Train & evaluate 1D-CNN signal modulation classifier
python -m unit1_signal_classification.train_classifier

# Subsystem 2: Benchmark TinyML INT8 quantization, pruning & export C header
python -m unit2_tinyml_edge.benchmark_edge
python -m unit2_tinyml_edge.export_c_header

# Subsystem 3: Train DQN reinforcement learning link adaptation policy
python -m unit3_rl_network_opt.train_rl

# Subsystem 4: Run speech feature extraction (MFCC) & train 2D-CNN KWS
python -m unit4_speech_analysis.train_kws

# Subsystem 5: Run RF propagation channel modeling & SNR regression
python -m unit5_rf_prediction.evaluate_rf
```

---

## 🔌 Microcontroller Hardware Deployment Guide (ESP32 / STM32)

The TinyML signal classifier is fully exported as a standalone C byte array in **[`artifacts/unit2/model_data.h`](artifacts/unit2/model_data.h)** (Total footprint: **57.84 KB Flash**, $< 8\text{ KB}$ SRAM).

### Firmware Integration Example (Arduino / ESP-IDF / STM32):

```c
#include "model_data.h"

// 1. Buffer for 128 complex baseband I/Q samples from ADC / SDR
float rx_iq_buffer[INPUT_CHANNELS][INPUT_LENGTH];

void loop() {
    // 2. Read baseband I/Q samples from radio frontend
    read_sdr_samples(rx_iq_buffer);

    // 3. Execute TinyML 1D-CNN Forward Pass using pre-compiled static weights
    int predicted_modulation = tinyml_cnn_infer(rx_iq_buffer);

    // 4. Output classified format
    Serial.printf("Detected Modulation: %s\n", MODULATION_LABELS[predicted_modulation]);
}
```

---

## 📂 Repository Structure

```
edge-cognitive-radio-transceiver/
├── README.md                      # Comprehensive project documentation
├── requirements.txt               # Dependencies
├── visual_cockpit.html            # Standalone 60 FPS interactive SDR mission control
├── web_simulator.py               # Flask server hosting telemetry on port 5050
├── simulate_trajectory.py         # 25-step dynamic mobility & fading simulation
├── main_pipeline.py               # Integrated snapshot simulation connecting all modules
│
├── unit1_signal_classification/   # 1D-CNN & TinyML RF modulation classifier
│   ├── dataset_generator.py       # Baseband I/Q modulation synthesizer (8 classes)
│   ├── model.py                   # Standard 1D-CNN and TinyML 1D-CNN architectures
│   └── train_classifier.py        # Training pipeline, confusion matrix & SNR curves
│
├── unit2_tinyml_edge/             # Edge AI optimization & embedded MCU deployment
│   ├── quantize_prune.py          # Dynamic INT8 quantization, 40% pruning, distillation
│   ├── benchmark_edge.py          # Flash memory, RAM, and latency profiling
│   └── export_c_header.py         # Exports weights to static C header (model_data.h)
│
├── unit3_rl_network_opt/          # Reinforcement learning dynamic link adaptation
│   ├── wireless_env.py            # Dynamic link adaptation Markov Decision Process
│   ├── q_learning_agent.py        # Tabular Q-learning baseline
│   ├── dqn_agent.py               # Deep Q-Network with Replay Buffer & Target Net
│   └── train_rl.py                # RL training & convergence reward curves
│
├── unit4_speech_analysis/         # Acoustic PTT command processing & KWS
│   ├── audio_features.py          # Pre-emphasis, framing, Hamming window, ZCR, MFCC
│   ├── speech_dataset.py          # Acoustic formant voice synthesizer
│   ├── kws_model.py               # 2D-CNN Keyword Spotting architecture
│   └── train_kws.py               # Training, Mel-spectrogram waterfall, confusion matrix
│
├── unit5_rf_prediction/           # RF propagation physics & ML SNR modeling
│   ├── channel_models.py          # Log-distance path loss, shadowing, Rayleigh/Rician fading
│   ├── snr_predictor.py           # Linear Reg, Random Forest, SVR, Gradient Boosting
│   └── evaluate_rf.py             # Performance metrics (RMSE, MAE, R²) and comparison bar charts
│
└── artifacts/                     # Generated evaluation plots, trained weights & C headers
    ├── simulation_trajectory_dashboard.png # 25-step mobility time-series dashboard
    ├── unit1/                     # rf_accuracy_vs_snr.png, rf_confusion_matrix.png, models
    ├── unit2/                     # tinyml_benchmark_comparison.png, model_data.h (57.84 KB)
    ├── unit3/                     # rl_convergence_rewards.png, dqn_agent.pt
    ├── unit4/                     # speech_spectrogram_mfcc.png, speech_kws_confusion_matrix.png
    └── unit5/                     # rf_models_comparison.png, rf_snr_predictor.pkl
```

---

## 📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
