"""
models/cnn_model.py
-------------------
Lightweight CNN that extracts a feature vector from a 64×64
satellite image.  The final FC layer produces `out_features`
dimensions used by the fusion model.

Architecture: 3 × (Conv → BN → ReLU → MaxPool) + AdaptiveAvgPool + FC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SatelliteCNN(nn.Module):
    """
    CNN feature extractor for 64×64 RGB satellite images.

    Args:
        out_features (int): Size of the output embedding vector.
        num_classes  (int): Number of weather classes (used for auxiliary head).
    """

    def __init__(self, out_features: int = 128, num_classes: int = 3):
        super().__init__()

        # ── Convolutional backbone ─────────────────────
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 64→32

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 32→16

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 16→8

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(2),  # → 2×2
        )

        # ── Embedding head ─────────────────────────────
        self.embed = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256 * 2 * 2, out_features),
            nn.ReLU(inplace=True),
        )

        # ── Auxiliary classifier (used in standalone mode) ─
        self.classifier = nn.Linear(out_features, num_classes)

    def forward(self, x: torch.Tensor, return_embedding: bool = True):
        """
        Args:
            x               : (B, 3, 64, 64)
            return_embedding: If True, return (B, out_features) embedding.
                              If False, return (B, num_classes) logits.
        """
        feat = self.features(x)                  # (B, 256, 2, 2)
        feat = feat.view(feat.size(0), -1)        # (B, 1024)
        emb  = self.embed(feat)                   # (B, out_features)

        if return_embedding:
            return emb
        return self.classifier(emb)
