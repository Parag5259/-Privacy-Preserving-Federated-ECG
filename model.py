"""Lightweight 1D CNN for ECG heartbeat classification."""
import torch
from torch import nn

class ECG1DCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv1d(1,16,7,padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16,32,5,padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32,64,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(64,32),nn.ReLU(),nn.Dropout(0.25),nn.Linear(32,num_classes))
    def forward(self,x): return self.classifier(self.features(x))
