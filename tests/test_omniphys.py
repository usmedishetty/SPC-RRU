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


def test_omniphys_v4_clean_bp_roundtrip(tmp_path):
    """Verify v4 clean-bandpass detrended spectral path trains, serializes, and preserves legacy defaults."""
    model = OmniPhysNet(
        in_channels=28,
        cond_dim=8,
        hr_bin_w=1,
        use_cm_chrom=True,
        clean_spec_bp=True,
        spec_temp=2.0,
    )
    t = torch.linspace(0.0, 5.0, 150)
    slow_drift = 25.0 * torch.sin(2.0 * torch.pi * 0.25 * t) + 10.0 * t
    cardiac_78 = 0.8 * torch.sin(2.0 * torch.pi * 1.30 * t)
    x = torch.zeros(2, 28, 150)
    for z in range(7):
        x[:, z * 4 + 1, :] = slow_drift + cardiac_78
        x[:, z * 4 + 3, :] = slow_drift + cardiac_78
    cond = torch.randn(2, 8)
    out = model(x, cond=cond)
    assert out["hr"]["fused"].shape == (2,)
    assert torch.isfinite(out["hr"]["fused"]).all()

    loss = OmniPhysComprehensiveLoss(fs=30.0, hr_bin_w=1)(out, gt_hr=torch.tensor([78.0, 78.0]))["loss_total"]
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    p_ckpt = tmp_path / "v4_test.pt"
    torch.save({"model_state_dict": model.state_dict(), "arch": model.get_arch_config()}, str(p_ckpt))
    reloaded = OmniPhysNet.from_pretrained(str(p_ckpt))
    assert reloaded.clean_spec_bp is True
    assert reloaded.spec_temp == 2.0

    # Legacy checkpoint without clean_spec_bp in arch config defaults safely to False / 1.0
    p_legacy = tmp_path / "v3_legacy.pt"
    torch.save({"model_state_dict": model.state_dict(), "arch": {"hr_bin_w": 1, "use_cm_chrom": True}}, str(p_legacy))
    legacy = OmniPhysNet.from_pretrained(str(p_legacy))
    assert legacy.clean_spec_bp is False
    assert legacy.spec_temp == 1.0



def test_omniphys_v5_prior_suppress_roundtrip(tmp_path):
    torch.manual_seed(7)
    x = torch.randn(2, 28, 150)
    cond = torch.randn(2, 8)
    model = OmniPhysNet(
        hr_bin_w=1,
        use_cm_chrom=True,
        clean_spec_bp=True,
        spec_temp=2.2,
        prior_scale=0.20,
        bin_proj_scale=0.70,
        wave_proj_scale=0.60,
        direct_hr_blend=0.05,
    )
    model.eval()
    with torch.no_grad():
        out1 = model(x, cond)

    assert out1["hr"]["bin_logits"].shape == (2, 141)
    arch = model.get_arch_config()
    assert arch["prior_scale"] == 0.20
    assert arch["direct_hr_blend"] == 0.05

    ckpt_path = tmp_path / "v5_roundtrip.pt"
    torch.save({"model_state_dict": model.state_dict(), "arch": arch}, str(ckpt_path))

    reloaded = OmniPhysNet.from_pretrained(str(ckpt_path), device="cpu")
    reloaded.eval()
    assert reloaded.prior_scale == 0.20
    assert reloaded.bin_proj_scale == 0.70
    assert reloaded.wave_proj_scale == 0.60
    assert reloaded.direct_hr_blend == 0.05
    with torch.no_grad():
        out2 = reloaded(x, cond)
    assert torch.allclose(out1["hr"]["fused"], out2["hr"]["fused"], atol=1e-5)

    legacy = OmniPhysNet()
    assert legacy.prior_scale == 1.0
    assert legacy.bin_proj_scale == 0.5
    assert legacy.wave_proj_scale == 0.5
    assert legacy.direct_hr_blend == 0.15
