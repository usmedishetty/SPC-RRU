"""
Unit tests for OmniPhysNet architecture, transfer learning, and comprehensive loss matrix.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import pytest

from src.models.omniphys import OmniPhysNet, OmniPhysComprehensiveLoss



def test_omniphys_net_forward_and_backward():
    torch.manual_seed(42)
    B, C, T = 4, 28, 150  # 5 seconds at 30 fps
    x = torch.randn(B, C, T)
    cond = torch.randn(B, 8)
    delta_t = torch.full((B, T), 1.0 / 30.0)

    model = OmniPhysNet(in_channels=28, cond_dim=8, latent_dim=64, ssm_state_dim=16)
    out = model(x, cond, delta_t=delta_t)

    assert "waveform" in out
    assert out["waveform"].shape == (B, T)
    assert out["hr"]["pred"].shape == (B,)
    assert out["spo2"]["pred"].shape == (B,)
    assert out["sbp"]["pred"].shape == (B,)
    assert out["dbp"]["pred"].shape == (B,)
    assert torch.all(out["hr"]["pred"] >= 42.0) and torch.all(out["hr"]["pred"] <= 180.0)
    assert torch.all(out["sbp"]["pred"] >= out["dbp"]["pred"])  # SBP > DBP physically guaranteed

    # Loss computation
    loss_fn = OmniPhysComprehensiveLoss(fs=30.0)
    gt_wave = torch.sin(2.0 * 3.14159 * 1.2 * torch.linspace(0, 5, T)).unsqueeze(0).repeat(B, 1)
    gt_hr = torch.tensor([72.0, 75.0, 68.0, 80.0])
    strata = torch.tensor([0, 1, 0, 1])

    losses = loss_fn(out, gt_wave=gt_wave, gt_hr=gt_hr, strata=strata)
    assert "loss_total" in losses
    assert losses["loss_total"].item() > 0.0
    assert not torch.isnan(losses["loss_total"])

    # Backward pass
    losses["loss_total"].backward()
    grad_norm = sum(p.grad.data.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    assert grad_norm > 0.0


def test_omniphys_transfer_competitor_weights():
    ckpt_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "competitors",
        "Mukund1243_facevitals",
        "data",
        "stage4_best_composite.pt",
    )
    if os.path.exists(ckpt_path):
        model = OmniPhysNet(in_channels=28, cond_dim=8)
        transferred = model.load_competitor_weights(ckpt_path)
        assert transferred >= 2  # Stem weights and biases transferred successfully
