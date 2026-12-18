"""Modest five-band 2D CNN architecture for lensed AGN binary classification."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class FiveBandCNN(nn.Module):
    """Lightweight 3-block 2D CNN for (5, 41, 41) multi-band cutouts.

    Outputs a single raw logit per object (use BCEWithLogitsLoss during training
    and torch.sigmoid for predicted probabilities).
    """

    def __init__(
        self,
        in_channels: int = 5,
        channels: tuple[int, int, int] = (32, 64, 128),
        hidden_dim: int = 32,
        dropout: float = 0.25,
    ) -> None:
        """Initialize convolutional blocks and classification head.

        Args:
            in_channels: Number of input bands (default 5 for g, r, i, z, y).
            channels: Output channels for the three conv blocks.
            hidden_dim: Hidden units in the fully connected head.
            dropout: Dropout probability before the FC head.
        """
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning shape (batch_size,) logits."""
        x = self.features(x)
        x = self.classifier(x)
        return x.squeeze(-1)


class CompactFiveBandCNN(nn.Module):
    """Improved compact 3-block 2D CNN with GELU and embedding extraction."""

    def __init__(
        self,
        in_channels: int = 5,
        channels: tuple[int, int, int] = (32, 64, 128),
        hidden_dim: int = 32,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return 128-D global-average-pooled embeddings."""
        feat_map = self.conv_blocks(x)
        return self.pool(feat_map).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning shape (batch_size,) logits."""
        emb = self.forward_embeddings(x)
        return self.head(emb).squeeze(-1)


class _GradientReversalFn(torch.autograd.Function):
    """Autograd function that acts as identity in forward and negates gradients in backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer (Ganin et al., 2016)."""

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return _GradientReversalFn.apply(x, alpha)


class DomainAdversarialFiveBandCNN(nn.Module):
    """DANN built on CompactFiveBandCNN encoder with lens and domain heads."""

    def __init__(
        self,
        in_channels: int = 5,
        channels: tuple[int, int, int] = (32, 64, 128),
        hidden_dim: int = 32,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.encoder = CompactFiveBandCNN(
            in_channels=in_channels,
            channels=channels,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        c3 = channels[2]
        self.grl = GradientReversalLayer()
        self.domain_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return 128-D shared encoder embeddings."""
        return self.encoder.forward_embeddings(x)

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (lens_logits, domain_logits) each of shape (batch_size,)."""
        emb = self.forward_embeddings(x)
        lens_logits = self.encoder.head(emb).squeeze(-1)
        dom_logits = self.domain_head(self.grl(emb, alpha=alpha)).squeeze(-1)
        return lens_logits, dom_logits
