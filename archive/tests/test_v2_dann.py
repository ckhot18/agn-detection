"""Unit tests for Phase 11D Domain-Adversarial Five-Band CNN (DANN)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lensed_agn.cnn_model import DomainAdversarialFiveBandCNN, GradientReversalLayer  # noqa: E402


def test_gradient_reversal_layer_forward_and_backward() -> None:
    """Verify GRL is identity in forward pass and negates*alpha in backward pass."""
    grl = GradientReversalLayer()
    x = torch.tensor([[1.0, -2.0, 3.0]], requires_grad=True)
    y = grl(x, alpha=0.5)
    assert torch.allclose(x, y)
    loss = (y * torch.tensor([[2.0, 4.0, -6.0]])).sum()
    loss.backward()
    expected_grad = -0.5 * torch.tensor([[2.0, 4.0, -6.0]])
    assert torch.allclose(x.grad, expected_grad)


def test_dann_two_head_output_shapes_and_loss() -> None:
    """Verify DomainAdversarialFiveBandCNN outputs and combined loss backward pass."""
    model = DomainAdversarialFiveBandCNN()
    x = torch.randn(4, 5, 41, 41)
    lens_logits, dom_logits = model(x, alpha=0.25)
    assert lens_logits.shape == (4,)
    assert dom_logits.shape == (4,)

    bce = torch.nn.BCEWithLogitsLoss()
    l_lens = bce(lens_logits[:2], torch.tensor([0.0, 1.0]))
    l_dom = bce(dom_logits, torch.tensor([0.0, 0.0, 1.0, 1.0]))
    loss = l_lens + l_dom
    loss.backward()
    assert torch.isfinite(loss)
