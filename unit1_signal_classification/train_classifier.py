"""
Unit 1: CNN Signal Classifier Training and Evaluation Pipeline
Trains 1D-CNN and TinyML-CNN on I/Q RF signals.
Evaluates accuracy across SNR ranges and saves confusion matrix and loss curves.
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

from .dataset_generator import create_modulation_dataset, MODULATION_CLASSES
from .model import Signal1DCNN, TinySignalCNN, count_parameters

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)
        
    return running_loss / total, correct / total

def evaluate_model(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data).item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return correct / total, np.array(all_preds), np.array(all_labels)

def evaluate_accuracy_vs_snr(model, X_test, y_test, snrs_test, device):
    """Calculates accuracy grouped by each specific SNR level."""
    model.eval()
    unique_snrs = np.unique(snrs_test)
    snr_acc_dict = {}
    
    with torch.no_grad():
        for snr in unique_snrs:
            mask = (snrs_test == snr)
            X_snr = torch.tensor(X_test[mask], dtype=torch.float32).to(device)
            y_snr = y_test[mask]
            
            outputs = model(X_snr)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            acc = np.mean(preds == y_snr)
            snr_acc_dict[snr] = acc
            
    return snr_acc_dict

def run_unit1_pipeline(output_dir="artifacts/unit1", epochs=15, batch_size=64):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Unit 1] Running on device: {device}")
    
    # Generate RF dataset
    print("[Unit 1] Generating Synthetic I/Q Modulation Dataset...")
    X, y, snrs, class_names = create_modulation_dataset(samples_per_mod_snr=100)
    
    # Train / Test Split (80/20)
    split_idx = int(0.8 * len(y))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    snrs_train, snrs_test = snrs[:split_idx], snrs[split_idx:]
    
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize Models
    standard_model = Signal1DCNN(num_classes=len(class_names)).to(device)
    tiny_model = TinySignalCNN(num_classes=len(class_names)).to(device)
    
    print(f"[Unit 1 Architecture] Standard 1D-CNN: {count_parameters(standard_model):,} params")
    print(f"[Unit 1 Architecture] TinyML 1D-CNN:    {count_parameters(tiny_model):,} params")
    
    # Train Standard 1D-CNN
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(standard_model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    print(f"\n[Unit 1] Training Standard 1D-CNN for {epochs} epochs...")
    train_losses, test_accs = [], []
    for epoch in range(1, epochs + 1):
        loss, train_acc = train_one_epoch(standard_model, train_loader, criterion, optimizer, device)
        test_acc, _, _ = evaluate_model(standard_model, test_loader, device)
        train_losses.append(loss)
        test_accs.append(test_acc)
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs:2d} | Loss: {loss:.4f} | Train Acc: {train_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}%")
            
    # Also train TinyML model for comparison
    print(f"\n[Unit 1] Training TinyML 1D-CNN for {epochs} epochs...")
    tiny_optimizer = optim.Adam(tiny_model.parameters(), lr=1.5e-3)
    for epoch in range(1, epochs + 1):
        train_one_epoch(tiny_model, train_loader, criterion, tiny_optimizer, device)
        
    final_acc_std, preds_std, labels_std = evaluate_model(standard_model, test_loader, device)
    final_acc_tiny, _, _ = evaluate_model(tiny_model, test_loader, device)
    
    print(f"\n[Unit 1 Results] Standard 1D-CNN Overall Test Accuracy: {final_acc_std*100:.2f}%")
    print(f"[Unit 1 Results] TinyML 1D-CNN Overall Test Accuracy:    {final_acc_tiny*100:.2f}%")
    
    # Calculate Accuracy vs SNR Curve
    snr_acc_std = evaluate_accuracy_vs_snr(standard_model, X_test, y_test, snrs_test, device)
    snr_acc_tiny = evaluate_accuracy_vs_snr(tiny_model, X_test, y_test, snrs_test, device)
    
    # Plot Accuracy vs SNR Curve
    plt.figure(figsize=(9, 5))
    snr_keys = sorted(snr_acc_std.keys())
    plt.plot(snr_keys, [snr_acc_std[s]*100 for s in snr_keys], 'o-', label='Standard 1D-CNN (280k params)', color='#2980b9', lw=2)
    plt.plot(snr_keys, [snr_acc_tiny[s]*100 for s in snr_keys], 's--', label='TinyML 1D-CNN (13k params)', color='#e67e22', lw=2)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xlabel('Signal-to-Noise Ratio (SNR) in dB')
    plt.ylabel('Classification Accuracy (%)')
    plt.title('Unit 1: CNN RF Modulation Classification Accuracy vs SNR')
    plt.legend()
    plt.ylim([0, 105])
    plt.tight_layout()
    snr_plot_path = os.path.join(output_dir, "rf_accuracy_vs_snr.png")
    plt.savefig(snr_plot_path, dpi=150)
    plt.close()
    
    # Plot Confusion Matrix for High SNR
    cm = confusion_matrix(labels_std, preds_std)
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Unit 1: RF Modulation Classification Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    
    # Label values in cells
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
                     
    plt.ylabel('True Modulation Label')
    plt.xlabel('Predicted Modulation Label')
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "rf_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    
    # Save Models
    std_path = os.path.join(output_dir, "standard_1d_cnn.pt")
    tiny_path = os.path.join(output_dir, "tiny_1d_cnn.pt")
    torch.save(standard_model.state_dict(), std_path)
    torch.save(tiny_model.state_dict(), tiny_path)
    
    print(f"[Unit 1] Models saved to {std_path} and {tiny_path}")
    print(f"[Unit 1] Plots saved to {snr_plot_path} and {cm_path}")
    return standard_model, tiny_model

if __name__ == "__main__":
    run_unit1_pipeline()
