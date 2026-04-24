"""
models/lstm_model.py
--------------------
Bidirectional LSTM that processes a sliding window of sensor
readings and outputs a fixed-size feature embedding.

The model accepts (B, seq_len, num_features) and returns
(B, out_features) which is fed into the fusion model.
"""

import torch
import torch.nn as nn


class SensorLSTM(nn.Module):
    """
    Bidirectional LSTM encoder for time-series sensor data.

    Args:
        input_size   : Number of sensor features per timestep.
        hidden_size  : Hidden units per LSTM layer.
        num_layers   : Stacked LSTM layers.
        out_features : Size of the projected output embedding.
        dropout      : Dropout between LSTM layers (inactive if num_layers==1).
    """

    def __init__(
        self,
        input_size:   int = 4,
        hidden_size:  int = 128,
        num_layers:   int = 2,
        out_features: int = 128,
        dropout:      float = 0.3,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            bidirectional = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        # bidirectional → 2 × hidden_size
        self.attn_w = nn.Linear(hidden_size * 2, 1)

        self.proj = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, out_features),
            nn.LayerNorm(out_features),
            nn.ReLU(inplace=True),
        )

    # ── Attention pooling over sequence ───────────────
    def _attend(self, outputs: torch.Tensor) -> torch.Tensor:
        """
        Soft attention over timesteps.
        outputs: (B, T, 2H)  →  context: (B, 2H)
        """
        scores  = self.attn_w(outputs).squeeze(-1)   # (B, T)
        weights = torch.softmax(scores, dim=-1)       # (B, T)
        context = (outputs * weights.unsqueeze(-1)).sum(dim=1)  # (B, 2H)
        return context

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len, input_size)
        Returns:
            embedding: (B, out_features)
        """
        out, _ = self.lstm(x)          # (B, T, 2H)
        ctx    = self._attend(out)     # (B, 2H)
        emb    = self.proj(ctx)        # (B, out_features)
        return emb
