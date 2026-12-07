"""1D CNN for RUL regression on multivariate sensor windows."""

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """Three-layer 1D CNN that maps (batch, 30, 14) sensor windows to scalar RUL.

    Input is transposed to (batch, channels=14, time=30) for Conv1d, then
    global-average-pooled over time before a linear head.
    """

    def __init__(self, in_features=14, seq_len=30):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(in_features, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        # x: (batch, seq_len, in_features)
        x = x.transpose(1, 2)          # -> (batch, in_features, seq_len)
        x = self.convs(x)              # -> (batch, 64, seq_len)
        x = x.mean(dim=2)              # global average pool -> (batch, 64)
        return self.head(x).squeeze(1)  # -> (batch,)
