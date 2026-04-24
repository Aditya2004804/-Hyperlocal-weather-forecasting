"""
models/fusion_model.py
----------------------
Multimodal Fusion Model
=======================
Combines:
  1. CNN embedding   (from satellite images)
  2. LSTM embedding  (from sensor time-series)
  3. Historical MLP  (from tabular historical data)

The fused representation is fed into:
  - A regression head → temperature prediction
  - A classification head → weather-type logits
"""

import torch
import torch.nn as nn
from .cnn_model  import SatelliteCNN
from .lstm_model import SensorLSTM


class HistoricalMLP(nn.Module):
    """Small MLP to encode the tabular historical feature vector."""

    def __init__(self, in_features: int = 7, out_features: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, out_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultimodalFusionModel(nn.Module):
    """
    End-to-end multimodal weather forecasting model.

    Forward inputs
    --------------
    ts_window   : (B, seq_len, sensor_features)   – sensor time-series
    sat_image   : (B, 3, 64, 64)                  – satellite image
    hist_feats  : (B, hist_features)               – historical tabular

    Outputs
    -------
    reg_out  : (B, 1)          – regression: predicted temperature
    cls_out  : (B, num_classes)– classification logits: weather type
    """

    def __init__(
        self,
        sensor_features: int = 4,
        hist_features:   int = 7,
        num_classes:     int = 3,
        cnn_embed:       int = 128,
        lstm_embed:      int = 128,
        hist_embed:      int = 64,
        seq_len:         int = 24,
    ):
        super().__init__()

        # ── Sub-encoders ──────────────────────────────
        self.cnn  = SatelliteCNN(out_features=cnn_embed,  num_classes=num_classes)
        self.lstm = SensorLSTM(input_size=sensor_features, out_features=lstm_embed)
        self.hist = HistoricalMLP(in_features=hist_features, out_features=hist_embed)

        # ── Cross-modal attention gate ─────────────────
        fusion_dim = cnn_embed + lstm_embed + hist_embed
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )

        # ── Shared fusion layers ──────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
        )

        # ── Output heads ──────────────────────────────
        self.reg_head = nn.Linear(128, 1)                  # temperature
        self.cls_head = nn.Linear(128, num_classes)         # weather type

    def forward(
        self,
        ts_window:  torch.Tensor,
        sat_image:  torch.Tensor,
        hist_feats: torch.Tensor,
    ):
        # Encode each modality
        cnn_emb  = self.cnn(sat_image,  return_embedding=True)   # (B, cnn_embed)
        lstm_emb = self.lstm(ts_window)                           # (B, lstm_embed)
        hist_emb = self.hist(hist_feats)                          # (B, hist_embed)

        # Concatenate + gated fusion
        fused = torch.cat([cnn_emb, lstm_emb, hist_emb], dim=-1) # (B, fusion_dim)
        gated = fused * self.gate(fused)                          # element-wise gate

        # Shared representation
        shared = self.fusion(gated)                               # (B, 128)

        # Predictions
        reg_out = self.reg_head(shared)                           # (B, 1)
        cls_out = self.cls_head(shared)                           # (B, num_classes)

        return reg_out, cls_out
