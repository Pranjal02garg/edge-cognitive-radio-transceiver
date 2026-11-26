"""
Unit 4: Speech Analysis & Keyword Spotting Training Pipeline
Extracts MFCCs, visualizes spectrograms, trains KWS 2D-CNN,
and saves the audio model and confusion matrix.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import confusion_matrix

from .audio_features import extract_mfcc, compute_zero_crossing_rate
from .speech_dataset import generate_speech_dataset, synthesize_keyword_audio, KEYWORD_LABELS
from .kws_model import KeywordSpottingCNN

def plot_acoustic_features(output_dir="artifacts/unit4"):
    os.makedirs(output_dir, exist_ok=True)
    sample_rate = 16000
    
    # Synthesize two distinct words to illustrate speech acoustics
    audio_trans = synthesize_keyword_audio("TRANSMIT", sample_rate=sample_rate)
    audio_emer = synthesize_keyword_audio("EMERGENCY", sample_rate=sample_rate)
    
    mfcc_trans, fbank_trans = extract_mfcc(audio_trans, sample_rate=sample_rate)
    mfcc_emer, fbank_emer = extract_mfcc(audio_emer, sample_rate=sample_rate)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    
    # Spectrogram & MFCC for "TRANSMIT"
    im1 = axes[0, 0].imshow(fbank_trans.T, aspect='auto', origin='lower', cmap='viridis')
    axes[0, 0].set_title('Log Mel-Spectrogram: "TRANSMIT"')
    axes[0, 0].set_ylabel('Mel Filter Index')
    plt.colorbar(im1, ax=axes[0, 0])
    
    im2 = axes[0, 1].imshow(mfcc_trans.T, aspect='auto', origin='lower', cmap='coolwarm')
    axes[0, 1].set_title('MFCC Features (13 Coefficients): "TRANSMIT"')
    axes[0, 1].set_ylabel('MFCC Index')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # Spectrogram & MFCC for "EMERGENCY"
    im3 = axes[1, 0].imshow(fbank_emer.T, aspect='auto', origin='lower', cmap='viridis')
    axes[1, 0].set_title('Log Mel-Spectrogram: "EMERGENCY"')
    axes[1, 0].set_ylabel('Mel Filter Index')
    axes[1, 0].set_xlabel('Time Frames (25ms window, 10ms hop)')
    plt.colorbar(im3, ax=axes[1, 0])
    
    im4 = axes[1, 1].imshow(mfcc_emer.T, aspect='auto', origin='lower', cmap='coolwarm')
    axes[1, 1].set_title('MFCC Features: "EMERGENCY"')
    axes[1, 1].set_ylabel('MFCC Index')
    axes[1, 1].set_xlabel('Time Frames (25ms window, 10ms hop)')
    plt.colorbar(im4, ax=axes[1, 1])
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "speech_spectrogram_mfcc.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[Unit 4] Acoustic feature visualization saved to {plot_path}")

def run_unit4_pipeline(output_dir="artifacts/unit4", epochs=15, batch_size=32):
    os.makedirs(output_dir, exist_ok=True)
    plot_acoustic_features(output_dir)
    
    print("[Unit 4] Generating Acoustic Speech Keyword Dataset...")
    X, y, labels = generate_speech_dataset(samples_per_class=100)
    
    split = int(0.8 * len(y))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
        batch_size=batch_size, shuffle=False
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeywordSpottingCNN(num_classes=len(labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=2e-3)
    
    print(f"[Unit 4] Training KWS 2D-CNN Model for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs:2d} | Loss: {running_loss/total:.4f} | Train Acc: {correct/total*100:.2f}%")
            
    # Evaluation
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())
            
    acc = np.mean(np.array(all_preds) == np.array(all_targets))
    print(f"\n[Unit 4 Results] Keyword Spotting Test Accuracy: {acc*100:.2f}%")
    
    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Greens)
    plt.title('Unit 4: Speech Keyword Spotting Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=35)
    plt.yticks(tick_marks, labels)
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black")
                     
    plt.ylabel('Spoken Keyword')
    plt.xlabel('Detected Keyword')
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "speech_kws_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    
    # Save Model
    model_path = os.path.join(output_dir, "kws_model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"[Unit 4] Model saved to {model_path}")
    print(f"[Unit 4] Confusion matrix saved to {cm_path}")
    return model

if __name__ == "__main__":
    run_unit4_pipeline()
