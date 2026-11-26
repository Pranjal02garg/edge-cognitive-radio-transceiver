"""
Unit 4: 2D-CNN Keyword Spotting (KWS) Architecture
Processes 2D Time-Frequency Mel-Spectrogram / MFCC representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class KeywordSpottingCNN(nn.Module):
    """
    2D-CNN for Audio Keyword Detection.
    Input shape: (Batch, 1, num_mfcc=13, time_frames=98)
    """
    def __init__(self, num_classes=5, num_mfcc=13, time_frames=98):
        super(KeywordSpottingCNN, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2) # (13, 98) -> (6, 49)
        
        # Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2) # (6, 49) -> (3, 24)
        
        # Block 3
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1)) # (3, 24) -> (1, 1)
        
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.fc(x)
        return logits

    def extract_embedding(self, x):
        """Extracts acoustic embedding feature for speaker identification / verification."""
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        return torch.flatten(x, 1)
