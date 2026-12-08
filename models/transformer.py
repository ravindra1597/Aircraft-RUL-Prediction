"""Lightweight Transformer encoder for FD001 RUL regression."""

import math

import torch
import torch.nn as nn


class TransformerRUL(nn.Module):
    """Map (batch, cycles, sensors) to one RUL prediction per window."""

    def __init__(self, in_features=14, seq_len=30, d_model=64,
                 nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        if d_model % 2 or d_model % nhead:
            raise ValueError("d_model must be even and divisible by nhead")
        self.embedding = nn.Linear(in_features, d_model)

        # Fixed sinusoidal encoding preserves the order of operating cycles.
        positions = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2] = torch.sin(positions * frequencies)
        pe[:, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer("positional_encoding", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

        # Construct layers independently so they have independent initial weights.
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead,
                dim_feedforward=dim_feedforward, dropout=dropout,
                batch_first=True,
            )
            for _ in range(num_layers)
        ])
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq_len, in_features)
        if x.shape[1] > self.positional_encoding.shape[1]:
            raise ValueError("Input exceeds configured sequence length")
        x = self.embedding(x)
        x = self.dropout(x + self.positional_encoding[:, :x.shape[1]].to(x.dtype))
        for layer in self.encoder:
            x = layer(x)
        x = x.mean(dim=1)  # average across cycles -> (batch, d_model)
        return self.head(x).squeeze(-1)  # -> (batch,)
