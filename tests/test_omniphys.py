"""
Unit tests for OmniPhysNet v2 architecture, transfer learning, and phase-safe loss matrix.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from src.models.omniphys import OmniPhysNet, OmniPhysComprehensiveLoss


def test_omniphys_net_forward_and_backward():
    torch.manual_seed(42)
    B, C, T = 4, 28, 150
    x = torch.randn(B, C, T)
    cond = torch.randn(B, 8)
    delta_t = torch.full((B, T), 1.0 / 30.0)

    model = OmniPhysNet(in_channels=28, cond_dim=8, latent_dim=64, ssm_state_dim=16)
    out = model(x, cond, delta_t=delta_t)

    assert "waveform" in out
    assert out["waveform"].shape == (B, T)
    assert out["zone_weights"].shape == (B, 7)
    assert torch.allclose(out["zone_weights"].sum(dim=-1), torch.ones(B), atol=1e-4)
    assert out["hr"]["pred"].shape == (B,)
    assert out["hr"]["fused"].shape == (B,)
    assert out["hr"]["spec_hr"].shape == (B,)
    assert out["hr"]["spec_logits"].shape == (B, 71)
    assert out["hr"]["bin_logits"].shape == (B, 71)
    assert out["hr"]["wave_logits"].shape == (B, 71)
    assert out["spo2"]["pred"].shape == (B,)
    assert out["sbp"]["pred"].shape == (B,)
    assert out["dbp"]["pred"].shape == (B,)
    assert torch.all(out["hr"]["pred"] >= 42.0) and torch.all(out["hr"]["pred"] <= 180.0)
    assert torch.all(out["sbp"]["pred"] >= out["dbp"]["pred"])

    # Loss computation with mixed real-wave mask
    loss_fn = OmniPhysComprehensiveLoss(fs=30.0)
    gt_wave = torch.sin(2.0 * 3.14159 * 1.2 * torch.linspace(0, 5, T)).unsqueeze(0).repeat(B, 1)
    gt_hr = torch.tensor([72.0, 75.0, 68.0, 80.0])
    strata = torch.tensor([0, 1, 0, 1])
    has_real = torch.tensor([1.0, 0.0, 1.0, 0.0])

    losses = loss_fn(out, gt_wave=gt_wave, gt_hr=gt_hr, strata=strata, has_real_wave=has_real)
    assert "loss_total" in losses
    assert "loss_bins" in losses
    assert "loss_spec_bins" in losses
    assert "loss_freq_target" in losses
    assert losses["loss_total"].item() > 0.0
    assert not torch.isnan(losses["loss_total"])

    # When has_real_wave is all zeros, Pearson waveform phase loss must be zero
    losses_no_wave = loss_fn(out, gt_wave=gt_wave, gt_hr=gt_hr, strata=strata, has_real_wave=torch.zeros(B))
    assert losses_no_wave["loss_pearson"].item() == 0.0

    # Backward pass
    losses["loss_total"].backward()
    grad_norm = sum(p.grad.data.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    assert grad_norm > 0.0


def test_omniphys_v3_chrom_highres():
    torch.manual_seed(7)
    B, C, T = 2, 28, 300
    x = torch.randn(B, C, T)
    cond = torch.randn(B, 8)
    model = OmniPhysNet(in_channels=28, cond_dim=8, hr_bin_w=1, use_cm_chrom=True)
    out = model(x, cond)
    assert out["hr"]["spec_logits"].shape == (B, 141)
    assert out["hr"]["bin_logits"].shape == (B, 141)
    assert out["hr"]["wave_logits"].shape == (B, 141)
    loss_fn = OmniPhysComprehensiveLoss(fs=30.0, hr_bin_w=1, bin_sigma=1.5, lambda_octave=0.4)
    losses = loss_fn(
        out,
        gt_wave=torch.randn(B, T),
        gt_hr=torch.tensor([65.0, 92.0]),
        strata=torch.tensor([0, 2]),
        has_real_wave=torch.tensor([1.0, 0.0]),
    )
    assert "loss_octave" in losses and losses["loss_total"].item() > 0.0

    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        ckpt_file = tf.name
    try:
        torch.save({"model_state_dict": model.state_dict(), "arch": model.get_arch_config()}, ckpt_file)
        reloaded = OmniPhysNet.from_pretrained(ckpt_file, device="cpu")
        assert reloaded.hr_n_bins == 141 and reloaded.use_cm_chrom is True
        ens = OmniPhysNet.predict_ensemble_batch([model, reloaded], x, cond)
        assert ens["hr"].shape == (B,) and torch.isfinite(ens["hr"]).all()
        assert ens["waveform"].shape == (B, T) and (ens["conf"] > 0).all()
    finally:
        if os.path.exists(ckpt_file):
            os.unlink(ckpt_file)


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
        assert transferred >= 2
