"""
Unit 1: CNN Model Architectures for RF Signal Classification
Implements:
1. Signal1DCNN: Full 1D CNN with Conv1D, BatchNorm, Pooling, Dropout for feature extraction.
2. TinySignalCNN: Lightweight compact CNN for TinyML / Edge deployment (<25K params).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Signal1DCNN(nn.Module):
    """
    Standard 1D-CNN for RF Signal Modulation Classification.
    Input shape: (Batch, 2, 128) where 2 corresponds to [In-phase, Quadrature] channels.
    """
    def __init__(self, num_classes=8, input_channels=2, sequence_len=128):
        super(Signal1DCNN, self).__init__()
        
        # Block 1: Feature Extraction
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(2) # 128 -> 64
        
        # Block 2
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(2) # 64 -> 32
        
        # Block 3
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.MaxPool1d(2) # 32 -> 16
        
        # Classifier Dense Layers
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 16, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: (B, 2, 128)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = torch.flatten(x, 1)
        x = self.dropout(F.relu(self.fc1(x)))
        logits = self.fc2(x)
        return logits


class TinySignalCNN(nn.Module):
    """
    TinyML Optimized CNN for Microcontroller / Edge Deployment.
    Parameter count: < 15,000 parameters.
    Designed for fast, low-RAM integer inference.
    """
    def __init__(self, num_classes=8, input_channels=2):
        super(TinySignalCNN, self).__init__()
        
        # Depthwise separable / lightweight conv structure
        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=5, stride=2, padding=2) # 128 -> 64
        self.relu1 = nn.ReLU()
        
        self.conv2 = nn.Conv1d(32, 48, kernel_size=3, stride=2, padding=1) # 64 -> 32
        self.relu2 = nn.ReLU()
        
        self.conv3 = nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1) # 32 -> 16
        self.relu3 = nn.ReLU()
        
        self.global_pool = nn.AdaptiveAvgPool1d(1) # 16 -> 1
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.relu3(self.conv3(x))
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        logits = self.fc(x)
        return logits

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    m1 = Signal1DCNN()
    m2 = TinySignalCNN()
    print(f"Standard 1D-CNN Parameter Count: {count_parameters(m1):,}")
    print(f"TinyML 1D-CNN Parameter Count: {count_parameters(m2):,}")
