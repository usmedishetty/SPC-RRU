"""
OmniPhysNet v2: Biophysical Continuous-Time State-Space + Cross-Zone Vascular &
Spectral-Harmonic Transformer for IEEE SP Cup 2027 (FaceVitals).

Integrates:
  1. Cross-Zone Vascular Attention & Quality Gate across 7 anatomical ROIs (C7/C3).
  2. Dilated Causal Depthwise TCN + Melanin ITA-FiLM conditioning (C2).
  3. Continuous-Time Diagonal SSM (Delta-t ZOH) for variable/low FPS (C5).
  4. Factorized Multidimensional Physiological Attention (C6/motion disentanglement).
  5. Spectral-Harmonic 71-Bin Frequency Network with 2f harmonic comb features
     and confidence-gated multi-head probability fusion.
  6. Phase-safe 8+ Component Physical & Fairness Loss Matrix (`has_real_wave` aware).
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.evaluation.crlb import CRLBVarianceFloor
from src.models.biophysical_optics import (
    DifferentiableKubelkaMunkPrior,
    DifferentiableWindkesselPrior,
)
from src.models.trace_student import (
    CausalDepthwiseConv1dBlock,
    ContinuousTimeDiagonalSSM,
)


def _compute_bpm_bin_matrix(
    nfft: int = 2048,
    fs: float = 30.0,
    bin_lo: int = 40,
    bin_hi: int = 180,
    bin_w: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact FFT-to-BPM projection matrix and 2f/0.5f harmonic index lookups."""
    cen = torch.arange(bin_lo, bin_hi + 1, bin_w).float()
    f_bpm = torch.fft.rfftfreq(nfft, d=1.0 / fs) * 60.0
    a_bins = (
        (f_bpm.view(-1, 1) > cen.view(1, -1) - bin_w / 2.0)
        & (f_bpm.view(-1, 1) <= cen.view(1, -1) + bin_w / 2.0)
    ).float()
    # Normalize each bin column by active FFT bins count to avoid bin-width bias
    col_sums = a_bins.sum(dim=0, keepdim=True).clamp(min=1.0)
    a_bins = a_bins / col_sums

    n_bins = len(cen)
    idx_2f = torch.clamp(torch.round((2.0 * cen - bin_lo) / bin_w).long(), 0, n_bins - 1)
    idx_hf = torch.clamp(torch.round((0.5 * cen - bin_lo) / bin_w).long(), 0, n_bins - 1)
    return cen, a_bins, idx_2f, idx_hf


def project_wave_log_psd(
    w: torch.Tensor,
    a_bins: torch.Tensor,
    nfft: int = 2048,
    clean_bp: bool = False,
    temp: float = 1.0,
    fs: float = 30.0,
) -> torch.Tensor:
    """
    Project (..., T) signal onto normalized cardiac [40..180 BPM] log-PSD.
    Handles arbitrary leading dimensions (e.g. [B, T] or [B, Z, T]).
    When clean_bp=True, removes linear trend and applies zero-phase spectral bandpass
    (0.72..3.10 Hz) to block 1/f respiratory/lighting leakage into cardiac bins.
    """
    with torch.autocast(device_type=w.device.type, enabled=False):
        wf = w.float()
        T = wf.shape[-1]
        wf = wf - wf.mean(dim=-1, keepdim=True)
        if clean_bp and T >= 16:
            t = torch.arange(T, device=wf.device, dtype=wf.dtype)
            t = t - t.mean()
            slope = (wf * t).sum(dim=-1, keepdim=True) / (t * t).sum().clamp(min=1e-6)
            wf = wf - slope * t
            freqs_t = torch.fft.rfftfreq(T, d=1.0 / fs, device=wf.device, dtype=wf.dtype)
            hp = torch.clamp((freqs_t - 0.72) / 0.14, 0.0, 1.0)
            lp = torch.clamp((3.10 - freqs_t) / 0.30, 0.0, 1.0)
            bp = 0.5 * (1.0 - torch.cos(math.pi * hp)) * 0.5 * (1.0 - torch.cos(math.pi * lp))
            wf = torch.fft.irfft(torch.fft.rfft(wf, dim=-1) * bp, n=T, dim=-1)
            wf = wf - wf.mean(dim=-1, keepdim=True)
        hann = torch.hann_window(T, device=wf.device, dtype=wf.dtype)
        wf = wf * hann
        power = (torch.fft.rfft(wf, n=nfft, dim=-1).abs() ** 2) @ a_bins
        rel = power / power.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        log_p = torch.log(rel + 1e-6) if clean_bp else torch.log(rel + 1e-5)
        return log_p * float(temp) if temp != 1.0 else log_p


class FactorizedPhysAttention(nn.Module):
    """Factorized Multidimensional Physiological Attention with identity-safe residual gate."""

    def __init__(self, channels: int = 64, rank: int = 8):
        super().__init__()
        self.channels = channels
        self.rank = rank
        self.basis_proj = nn.Conv1d(channels, rank, kernel_size=1, bias=False)
        self.coef_proj = nn.Conv1d(channels, rank, kernel_size=3, padding=1, bias=False)
        self.recon_proj = nn.Conv1d(rank, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(4, channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.softmax(self.basis_proj(x), dim=1)
        v = torch.sigmoid(self.coef_proj(x))
        out = self.norm(self.recon_proj(u * v))
        return x + self.gamma * out


class CrossZoneVascularEncoder(nn.Module):
    """
    Separately encodes the 7 facial vascular zones [R, G, B, POS], computes each
    zone's quality/occlusion weight via Cross-Zone Transformer attention, and outputs
    both clean fused spatiotemporal features and quality-attended multi-zone spectra.
    """

    def __init__(
        self,
        n_zones: int = 7,
        ch_per_zone: int = 4,
        zone_dim: int = 32,
        out_dim: int = 64,
        cond_dim: int = 32,
        n_bins: int = 71,
        use_cm_chrom: bool = False,
        clean_spec_bp: bool = False,
        spec_temp: float = 1.0,
    ):
        super().__init__()
        self.n_zones = n_zones
        self.ch_per_zone = ch_per_zone
        self.zone_dim = zone_dim
        self.use_cm_chrom = bool(use_cm_chrom)
        self.clean_spec_bp = bool(clean_spec_bp)
        self.spec_temp = float(spec_temp)
        eff_in_ch = ch_per_zone + 1 if self.use_cm_chrom else ch_per_zone

        # Shared multi-scale temporal stem across all 7 zones
        self.z_conv1 = nn.Conv1d(eff_in_ch, zone_dim, kernel_size=5, padding=2)
        self.z_norm1 = nn.GroupNorm(4, zone_dim)
        self.z_conv2 = nn.Conv1d(zone_dim, zone_dim, kernel_size=7, padding=6, dilation=2)
        self.z_norm2 = nn.GroupNorm(4, zone_dim)
        self.z_film = nn.Linear(cond_dim, zone_dim * 2)

        # Zone token builder from AC energy + spectral stats + zone embedding
        self.zone_emb = nn.Parameter(torch.randn(1, n_zones, 32) * 0.02)
        # Quality stats per zone: std, diff_rms, max_abs, peak_psd_max, psd_entropy = 5
        self.token_proj = nn.Sequential(
            nn.Linear(zone_dim * 2 + 5 + 32, 48),
            nn.GELU(),
            nn.Linear(48, 48),
        )
        self.cond_token_proj = nn.Linear(cond_dim, 48)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=48,
            nhead=4,
            dim_feedforward=96,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_zone_attn = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.zone_weight_head = nn.Linear(48, 1)

        # Project attended zone waveforms back into backbone residual + zone BVP
        self.zone_to_out = nn.Conv1d(zone_dim + 48, out_dim, kernel_size=1)
        self.zone_gamma = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x_channels: torch.Tensor,
        c_embed: torch.Tensor,
        a_bins: torch.Tensor,
        nfft: int = 2048,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T = x_channels.shape
        needed = self.n_zones * self.ch_per_zone
        if C < needed:
            pad = torch.zeros(B, needed - C, T, device=x_channels.device, dtype=x_channels.dtype)
            xz = torch.cat([x_channels, pad], dim=1)
        else:
            xz = x_channels[:, :needed, :]

        # Reshape [B, Z, 4, T] and remove per-window DC mean per channel
        xz = xz.view(B, self.n_zones, self.ch_per_zone, T)
        xz = xz - xz.mean(dim=-1, keepdim=True)

        # Dynamically append CHROM (de Haan 2013) orthogonal chrominance per facial zone
        # without subtracting median across zones so low-SNR in-phase clinical pulse survives.
        if self.use_cm_chrom:
            r, g, b = xz[:, :, 0, :], xz[:, :, 1, :], xz[:, :, 2, :]
            xs = 3.0 * r - 2.0 * g
            ys = 1.5 * r + g - 1.5 * b
            alpha = (torch.std(xs, dim=-1, keepdim=True) / (torch.std(ys, dim=-1, keepdim=True) + 1e-4)).clamp(0.1, 10.0)
            chrom_raw = xs - alpha * ys
            chrom_raw = chrom_raw - chrom_raw.mean(dim=-1, keepdim=True)
            chrom_ch = chrom_raw / (torch.std(chrom_raw, dim=-1, keepdim=True) + 1e-4)
            xz_feat = torch.cat([xz, chrom_ch.unsqueeze(2)], dim=2)
        else:
            chrom_ch = None
            xz_feat = xz

        # Shared temporal zone encoding
        z_flat = xz_feat.reshape(B * self.n_zones, xz_feat.shape[2], T)
        h = F.gelu(self.z_norm1(self.z_conv1(z_flat)))
        h2 = F.gelu(self.z_norm2(self.z_conv2(h)))
        h = h + h2
        # ITA/condition FiLM per zone
        film = self.z_film(c_embed).unsqueeze(1).expand(B, self.n_zones, -1).reshape(B * self.n_zones, -1, 1)
        gamma, beta = film.chunk(2, dim=1)
        h = h * (1.0 + gamma) + beta  # [B*Z, zone_dim, T]
        h_zones = h.view(B, self.n_zones, self.zone_dim, T)

        # Per-zone POS (ch 3) and Green (ch 1) Log-PSD on cardiac BPM bins
        pos_ch = xz[:, :, 3, :]  # [B, Z, T]
        grn_ch = xz[:, :, 1, :]  # [B, Z, T]
        zone_log_psd_pos = project_wave_log_psd(
            pos_ch, a_bins, nfft=nfft, clean_bp=self.clean_spec_bp, temp=self.spec_temp
        )
        zone_log_psd_grn = project_wave_log_psd(
            grn_ch, a_bins, nfft=nfft, clean_bp=self.clean_spec_bp, temp=self.spec_temp
        )
        zone_prob_pos = F.softmax(zone_log_psd_pos, dim=-1)

        # Zero-masked / dead zone energy detection (critical for C7 surgical mask)
        zone_rms = torch.sqrt((xz ** 2).mean(dim=(2, 3)) + 1e-8)  # [B, Z]
        live_mask = (zone_rms > 1e-4).float()  # [B, Z]

        # Non-zero-canceling AC features per zone
        h_std = torch.std(h_zones, dim=-1)  # [B, Z, D]
        h_d1 = torch.sqrt(((h_zones[:, :, :, 1:] - h_zones[:, :, :, :-1]) ** 2).mean(dim=-1) + 1e-7) if T > 1 else torch.zeros_like(h_std)
        diff_rms = torch.sqrt(((xz[:, :, :, 1:] - xz[:, :, :, :-1]) ** 2).mean(dim=(2, 3)) + 1e-8) if T > 1 else zone_rms
        max_abs = xz.abs().amax(dim=(2, 3))
        peak_p = zone_prob_pos.amax(dim=-1)
        ent = -(zone_prob_pos * torch.log(zone_prob_pos + 1e-9)).sum(dim=-1) / math.log(zone_prob_pos.shape[-1])
        q_stats = torch.stack([zone_rms, diff_rms, max_abs, peak_p, ent], dim=-1)  # [B, Z, 5]

        z_emb = self.zone_emb.expand(B, -1, -1)
        z_tokens = self.token_proj(torch.cat([h_std, h_d1, q_stats, z_emb], dim=-1))  # [B, Z, 48]
        c_tok = self.cond_token_proj(c_embed).unsqueeze(1)  # [B, 1, 48]

        seq = torch.cat([c_tok, z_tokens], dim=1)  # [B, Z+1, 48]
        ctx = self.cross_zone_attn(seq)[:, 1:, :]  # [B, Z, 48]

        raw_scores = self.zone_weight_head(ctx).squeeze(-1)  # [B, Z]
        # Suppress masked/dead zones before softmax (keep fallback if all masked)
        has_any_live = (live_mask.sum(dim=-1, keepdim=True) > 0.5).float()
        masked_scores = raw_scores - (1.0 - live_mask) * has_any_live * 25.0
        zone_weights = F.softmax(masked_scores, dim=-1)  # [B, Z]

        # Quality-weighted temporal fusion + cross-zone token modulation -> [B, out_dim, T]
        w_expanded = zone_weights.view(B, self.n_zones, 1, 1)
        h_fused = (h_zones * w_expanded).sum(dim=1)  # [B, zone_dim, T]
        ctx_global = (ctx * zone_weights.unsqueeze(-1)).sum(dim=1)  # [B, 48]
        zone_temporal_feat = self.zone_to_out(
            torch.cat([h_fused, ctx_global.unsqueeze(-1).expand(-1, -1, T)], dim=1)
        )

        # Quality-attended spectral power across zones (log-space weighted probability)
        attended_pos_spec = torch.log(
            (zone_weights.unsqueeze(-1) * zone_prob_pos).sum(dim=1).clamp(min=1e-7)
        )
        zone_prob_grn = F.softmax(zone_log_psd_grn, dim=-1)
        attended_grn_spec = torch.log(
            (zone_weights.unsqueeze(-1) * zone_prob_grn).sum(dim=1).clamp(min=1e-7)
        )
        # Stack [attended_pos, attended_grn, max_zone_pos (+ attended_chrom in v3)]
        max_pos_spec = zone_log_psd_pos.amax(dim=1)
        spec_list = [attended_pos_spec, attended_grn_spec, max_pos_spec]
        if self.use_cm_chrom and chrom_ch is not None:
            zone_log_psd_chr = project_wave_log_psd(
                chrom_ch, a_bins, nfft=nfft, clean_bp=self.clean_spec_bp, temp=self.spec_temp
            )
            zone_prob_chr = F.softmax(zone_log_psd_chr, dim=-1)
            attended_chr_spec = torch.log(
                (zone_weights.unsqueeze(-1) * zone_prob_chr).sum(dim=1).clamp(min=1e-7)
            )
            spec_list.append(attended_chr_spec)
        zone_spectra = torch.stack(spec_list, dim=1)
        return zone_temporal_feat, zone_spectra, zone_weights, ctx_global


class SpectralHarmonicHead(nn.Module):
    """
    Dual-Domain Frequency-Axis Dilated CNN + Self-Attention over [40..180 BPM, 71 bins].
    Explicitly combines waveform spectrum, quality-attended multi-zone spectra, latent
    SSM group spectra, and 2f/0.5f harmonic lookup cues to eliminate octave & 2.5 Hz errors.
    """

    def __init__(
        self,
        latent_groups: int = 8,
        n_bins: int = 71,
        cond_dim: int = 32,
        n_zone_spec: int = 3,
        clean_spec_bp: bool = False,
        spec_temp: float = 1.0,
    ):
        super().__init__()
        self.latent_groups = latent_groups
        self.clean_spec_bp = bool(clean_spec_bp)
        self.spec_temp = float(spec_temp)
        # Channels: wave(1) + zone_specs(3 or 4) + latent_groups(8) + harmonics(2: 2f, 0.5f) + freq_pos(1)
        in_ch = 1 + n_zone_spec + latent_groups + 2 + 1
        hid = 48
        self.in_proj = nn.Conv1d(in_ch, hid, kernel_size=3, padding=1)
        self.conv1 = nn.Conv1d(hid, hid, kernel_size=5, padding=2)
        self.norm1 = nn.GroupNorm(4, hid)
        self.conv2 = nn.Conv1d(hid, hid, kernel_size=5, padding=4, dilation=2)
        self.norm2 = nn.GroupNorm(4, hid)
        self.film = nn.Linear(cond_dim, hid * 2)

        freq_attn_layer = nn.TransformerEncoderLayer(
            d_model=hid,
            nhead=4,
            dim_feedforward=96,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.freq_attn = nn.TransformerEncoder(freq_attn_layer, num_layers=1, enable_nested_tensor=False)
        self.out_head = nn.Conv1d(hid, 1, kernel_size=3, padding=1)

    def forward(
        self,
        w_logits: torch.Tensor,
        zone_spectra: torch.Tensor,
        z_hemo_seq: torch.Tensor,
        c_embed: torch.Tensor,
        a_bins: torch.Tensor,
        bin_centres: torch.Tensor,
        idx_2f: torch.Tensor,
        idx_hf: torch.Tensor,
        nfft: int = 2048,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, T = z_hemo_seq.shape
        # Pool 64 latent channels into 8 coherent groups and project to cardiac BPM bins
        z_grp = z_hemo_seq.view(B, self.latent_groups, -1, T).mean(dim=2)  # [B, 8, T]
        latent_spec = project_wave_log_psd(
            z_grp, a_bins, nfft=nfft, clean_bp=self.clean_spec_bp, temp=self.spec_temp
        )

        # Normalized log-PSD of waveform + multi-zone POS/Green
        w_spec = torch.log(F.softmax(w_logits.float(), dim=-1) + 1e-6)  # [B, 71]
        pos_spec = zone_spectra[:, 0, :]  # [B, 71]

        # Explicit 2f & 0.5f harmonic alignment from both waveform and attended zone POS
        harm_2f = 0.5 * (w_spec[:, idx_2f] + pos_spec[:, idx_2f])
        harm_hf = 0.5 * (w_spec[:, idx_hf] + pos_spec[:, idx_hf])

        pos_enc = ((bin_centres - 40.0) / 140.0).view(1, 1, -1).expand(B, 1, -1)

        spec_in = torch.cat(
            [
                w_spec.unsqueeze(1),
                zone_spectra,
                latent_spec,
                harm_2f.unsqueeze(1),
                harm_hf.unsqueeze(1),
                pos_enc,
            ],
            dim=1,
        )  # [B, 15, 71]

        x = F.gelu(self.in_proj(spec_in))
        h = F.gelu(self.norm1(self.conv1(x))) + x
        h = F.gelu(self.norm2(self.conv2(h))) + h
        film = self.film(c_embed).unsqueeze(-1)
        g, b = film.chunk(2, dim=1)
        h = h * (1.0 + g) + b

        h_seq = self.freq_attn(h.transpose(1, 2)).transpose(1, 2) + h
        spec_logits = self.out_head(h_seq).squeeze(1)  # [B, 71]
        # Peak-attended summary preserves BPM spectral location rather than averaging it out
        p_peak = F.softmax(spec_logits.float(), dim=-1).unsqueeze(1)
        spec_summary = (h_seq * p_peak).sum(dim=-1)  # [B, 48]
        return spec_logits, spec_summary


class OmniPhysNet(nn.Module):
    """
    OmniPhysNet v2: Cross-Zone Vascular Transformer + Continuous-Time ZOH ODE +
    Dual-Domain Spectral-Harmonic Architecture.
    Accepts (B, 28, T) multi-ROI physiological tensor and (B, cond_dim) metadata conditioning.
    """

    def __init__(
        self,
        in_channels: int = 28,
        cond_dim: int = 8,
        latent_dim: int = 64,
        ssm_state_dim: int = 16,
        dropout: float = 0.1,
        hr_bin_w: int = 2,
        wave_nfft: Optional[int] = None,
        use_cm_chrom: bool = False,
        clean_spec_bp: bool = False,
        spec_temp: float = 1.0,
        prior_scale: float = 1.0,
        bin_proj_scale: float = 0.5,
        wave_proj_scale: float = 0.5,
        direct_hr_blend: float = 0.15,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim
        self.ssm_state_dim = ssm_state_dim
        self.use_cm_chrom = bool(use_cm_chrom)
        self.clean_spec_bp = bool(clean_spec_bp)
        self.spec_temp = float(spec_temp)
        self.prior_scale = float(prior_scale)
        self.bin_proj_scale = float(bin_proj_scale)
        self.wave_proj_scale = float(wave_proj_scale)
        self.direct_hr_blend = float(direct_hr_blend)

        # Metadata conditioning embedding (ITA, lux, fps, age, sbp, dbp, spo2, occlusion)
        self.cond_embed = nn.Sequential(
            nn.Linear(cond_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )

        # Classic compatible stem + dilated causal TCN backbone
        self.stem = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.tcn_blocks = nn.ModuleList([
            CausalDepthwiseConv1dBlock(64, 64, kernel_size=3, dilation=1, cond_dim=32),
            CausalDepthwiseConv1dBlock(64, 64, kernel_size=3, dilation=2, cond_dim=32),
            CausalDepthwiseConv1dBlock(64, 64, kernel_size=3, dilation=4, cond_dim=32),
            CausalDepthwiseConv1dBlock(64, latent_dim, kernel_size=3, dilation=8, cond_dim=32),
        ])

        self.hr_bin_lo = 40
        self.hr_bin_hi = 180
        self.hr_bin_w = int(hr_bin_w)
        self.hr_n_bins = (self.hr_bin_hi - self.hr_bin_lo) // self.hr_bin_w + 1  # 71 (v2) or 141 (v3)
        self.wave_nfft = int(wave_nfft) if wave_nfft is not None else (8192 if self.hr_bin_w == 1 else 4096)
        # Zero out clinical ground-truth biometrics [age, sbp, dbp, spo2] for HR so prediction relies purely on video optics
        self.register_buffer("cam_cond_mask", torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]))

        cen, a_bins, idx_2f, idx_hf = _compute_bpm_bin_matrix(
            self.wave_nfft, 30.0, self.hr_bin_lo, self.hr_bin_hi, self.hr_bin_w
        )
        self.register_buffer("bin_centres", cen)
        self.register_buffer("A_bins", a_bins)
        self.register_buffer("idx_2f", idx_2f)
        self.register_buffer("idx_hf", idx_hf)

        # Rank-1 Cross-Zone Vascular Encoder & Attention
        self.zone_encoder = CrossZoneVascularEncoder(
            n_zones=7,
            ch_per_zone=4,
            zone_dim=32,
            out_dim=64,
            cond_dim=32,
            n_bins=self.hr_n_bins,
            use_cm_chrom=self.use_cm_chrom,
            clean_spec_bp=self.clean_spec_bp,
            spec_temp=self.spec_temp,
        )

        # 2-Layer Continuous-Time Diagonal Linear Delta-t SSM (C5 <= 10 fps)
        self.ssm_layer1 = ContinuousTimeDiagonalSSM(d_model=latent_dim, d_state=ssm_state_dim)
        self.ssm_layer2 = ContinuousTimeDiagonalSSM(d_model=latent_dim, d_state=ssm_state_dim)

        # Factorized Multidimensional Physiological Attention
        self.factorized_attn = FactorizedPhysAttention(channels=latent_dim, rank=8)

        # Disentanglement Subspace Split (C6)
        self.hemo_proj = nn.Conv1d(latent_dim, latent_dim, kernel_size=1)
        self.tex_proj = nn.Conv1d(latent_dim, 16, kernel_size=1)

        # Waveform Reconstruction Head (temporal residual refinement for crisp BVP peaks)
        self.waveform_head = nn.Sequential(
            nn.Conv1d(latent_dim, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 1, kernel_size=1),
        )

        # Spectral-Harmonic Frequency Network (71 bins v2 / 141 bins v3)
        self.spectral_head = SpectralHarmonicHead(
            latent_groups=8,
            n_bins=self.hr_n_bins,
            cond_dim=32,
            n_zone_spec=4 if self.use_cm_chrom else 3,
            clean_spec_bp=self.clean_spec_bp,
            spec_temp=self.spec_temp,
        )

        # Frequency-aware temporal HR head
        self.hr_feat = nn.Linear(latent_dim + 32, 32)
        self.hr_freq_proj = nn.Linear(latent_dim * 2 + 48 + 48, 32)
        self.hr_head = nn.Linear(32, 2)
        self.hr_bin_head = nn.Linear(32, self.hr_n_bins)
        self.hr_bin_proj = nn.Linear(self.hr_n_bins, self.hr_n_bins)

        # Learned modality reliability prior across [spec, bin, wave] favoring spectral + waveform FFT
        self.head_fusion_logits = nn.Parameter(torch.tensor([1.0, 0.2, 1.1]))

        # SpO2 & BP Multi-Task Heads (Retained cleanly for Round 2+ compatibility)
        self.spo2_head = nn.Linear(latent_dim + 32 + 32 + 4, 2)
        self.bp_head = nn.Linear(latent_dim + 32 + 32 + 4, 4)

        self.crlb_floor = CRLBVarianceFloor(min_var_eps=1e-4)

    def load_competitor_weights(self, checkpoint_path: str) -> int:
        """Warm-starts compatible layers from competitor checkpoint."""
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                sd = ckpt["state_dict"]
            elif isinstance(ckpt, dict) and "model" in ckpt:
                sd = ckpt["model"]
            else:
                sd = ckpt

            transferred = 0
            model_sd = self.state_dict()
            for k, v in sd.items():
                if k in model_sd and model_sd[k].shape == v.shape:
                    model_sd[k].copy_(v)
                    transferred += 1
            return transferred
        except Exception:
            return 0

    def get_arch_config(self) -> Dict[str, Any]:
        """Serialize architectural dimensions cleanly inside checkpoints."""
        return {
            "in_channels": self.in_channels,
            "cond_dim": self.cond_dim,
            "latent_dim": self.latent_dim,
            "ssm_state_dim": self.ssm_state_dim,
            "hr_bin_w": self.hr_bin_w,
            "wave_nfft": self.wave_nfft,
            "use_cm_chrom": self.use_cm_chrom,
            "clean_spec_bp": self.clean_spec_bp,
            "spec_temp": self.spec_temp,
            "prior_scale": self.prior_scale,
            "bin_proj_scale": self.bin_proj_scale,
            "wave_proj_scale": self.wave_proj_scale,
            "direct_hr_blend": self.direct_hr_blend,
        }

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, device: str = "cpu", **kwargs) -> "OmniPhysNet":
        """Loads OmniPhysNet checkpoint cleanly, auto-detecting v2 (71-bin) vs v3 (141-bin + CHROM)."""
        path = Path(checkpoint_path)
        if path.exists():
            ckpt = torch.load(path, map_location=device, weights_only=False)
            sd = ckpt.get("model_state_dict", ckpt.get("model", ckpt.get("state_dict", ckpt)))
            arch_cfg = dict(ckpt.get("arch", {})) if isinstance(ckpt, dict) else {}
            if not arch_cfg and isinstance(sd, dict):
                if "bin_centres" in sd and len(sd["bin_centres"]) > 100:
                    arch_cfg["hr_bin_w"] = 1
                    arch_cfg["wave_nfft"] = 8192
                if "zone_encoder.z_conv1.weight" in sd and sd["zone_encoder.z_conv1.weight"].shape[1] in (5, 8):
                    arch_cfg["use_cm_chrom"] = True
            merged = {**arch_cfg, **kwargs}
            model = cls(**merged)
            model_sd = model.state_dict()
            filtered = {k: v for k, v in sd.items() if k in model_sd and model_sd[k].shape == v.shape}
            missing, unexpected = model.load_state_dict(filtered, strict=False)
            print(
                f"[OmniPhysNet] Loaded weights from {path.name} "
                f"(matched={len(filtered)}, missing={len(missing)}, skipped={len(sd)-len(filtered)})"
            )
            return model.to(device)
        return cls(**kwargs).to(device)

    def wave_logits(self, w: torch.Tensor) -> torch.Tensor:
        """Project reconstructed waveform PSD onto discrete BPM bins [40..180]."""
        return project_wave_log_psd(
            w, self.A_bins, nfft=self.wave_nfft, clean_bp=self.clean_spec_bp, temp=self.spec_temp
        )

    def decode_bins(self, logits: torch.Tensor, half: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Local soft-argmax decoding around argmax bin within +/- 6 BPM."""
        p = F.softmax(logits.float(), dim=-1)
        return self._decode_probs(p, half=half)

    def _decode_probs(self, p: torch.Tensor, half: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if half is None:
            half = max(3, int(round(6.0 / max(1, self.hr_bin_w))))
        k = p.argmax(dim=-1, keepdim=True)
        idx = torch.arange(self.hr_n_bins, device=p.device).view(*([1] * (p.dim() - 1)), self.hr_n_bins)
        mask = ((idx - k).abs() <= half).float()
        pm = p * mask
        mass = pm.sum(dim=-1)
        hr_est = (pm * self.bin_centres).sum(dim=-1) / mass.clamp(min=1e-8)
        return hr_est, mass

    def forward(
        self,
        x_channels: torch.Tensor,
        cond: torch.Tensor,
        delta_t: Optional[torch.Tensor] = None,
        snr_linear: Optional[torch.Tensor] = None,
        ssm_states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        B, C, T = x_channels.shape
        device = x_channels.device

        # Embed strictly camera-observable context [ITA, lux, fps, occlusion] to block biometric leakage
        cond_cam = cond * self.cam_cond_mask.to(cond.dtype)
        c_embed = self.cond_embed(cond_cam)  # [B, 32]

        # Cross-Zone Vascular Encoder + Quality Attention
        zone_feat, zone_spectra, zone_weights, zone_ctx = self.zone_encoder(
            x_channels, c_embed, self.A_bins, nfft=self.wave_nfft
        )

        # Combine classic stem + quality-attended zone temporal features
        x = self.stem(x_channels) + self.zone_encoder.zone_gamma * zone_feat
        for block in self.tcn_blocks:
            x = block(x, c_embed)

        # Continuous-Time Diagonal SSM Sequence Modeling
        h1_init, h2_init = ssm_states if ssm_states is not None else (None, None)
        g1, h1_next = self.ssm_layer1(x, delta_t=delta_t, h_init=h1_init)
        g2, h2_next = self.ssm_layer2(g1 + x, delta_t=delta_t, h_init=h2_init)
        feat_ssm = g2 + x
        feat = self.factorized_attn(feat_ssm)

        # Disentangle hemodynamic pulse from slow texture artifacts
        z_hemo_seq = self.hemo_proj(feat)
        z_tex_seq = self.tex_proj(feat)
        waveform = self.waveform_head(z_hemo_seq).squeeze(1)

        # AC-preserving pooling (never discard oscillating cardiac energy via mean-only pooling)
        z_hemo = z_hemo_seq.mean(dim=-1)
        z_tex = z_tex_seq.mean(dim=-1)
        z_hemo_std = torch.std(z_hemo_seq, dim=-1)
        z_hemo_d1 = (
            torch.sqrt(((z_hemo_seq[:, :, 1:] - z_hemo_seq[:, :, :-1]) ** 2).mean(dim=-1) + 1e-7)
            if T > 1
            else torch.zeros_like(z_hemo)
        )

        # Dual-Domain Spectral-Harmonic Frequency Network
        w_logits = self.wave_logits(waveform)
        spec_logits, spec_summary = self.spectral_head(
            w_logits=w_logits,
            zone_spectra=zone_spectra,
            z_hemo_seq=z_hemo_seq,
            c_embed=c_embed,
            a_bins=self.A_bins,
            bin_centres=self.bin_centres,
            idx_2f=self.idx_2f,
            idx_hf=self.idx_hf,
            nfft=self.wave_nfft,
        )

        # Frequency-aware temporal + spectral HR head
        fused_base = torch.cat([z_hemo, c_embed], dim=-1)
        ac_freq_ctx = torch.cat([z_hemo_std, z_hemo_d1, spec_summary, zone_ctx], dim=-1)
        h_hr = F.gelu(self.hr_feat(fused_base) + self.hr_freq_proj(ac_freq_ctx))
        hr_out = self.hr_head(h_hr)
        hr_pred = torch.sigmoid(hr_out[:, 0]) * 138.0 + 42.0
        bin_logits = (
            self.prior_scale * self.hr_bin_head(h_hr)
            + self.bin_proj_scale * self.hr_bin_proj(spec_logits)
            + self.wave_proj_scale * w_logits
        )

        # Confidence-gated mixture over [spec, bin, wave] probability distributions
        p_spec = F.softmax(spec_logits.float(), dim=-1)
        p_bin = F.softmax(bin_logits.float(), dim=-1)
        p_wave = F.softmax(w_logits.float(), dim=-1)

        spec_hr, spec_conf = self._decode_probs(p_spec)
        bin_hr, bin_conf = self._decode_probs(p_bin)
        wave_hr, wave_conf = self._decode_probs(p_wave)

        conf_stack = torch.stack([spec_conf, bin_conf, wave_conf], dim=-1).clamp(min=1e-3)
        head_weights = F.softmax(self.head_fusion_logits.unsqueeze(0) + torch.log(conf_stack), dim=-1)
        p_mix = (
            head_weights[:, 0:1] * p_spec
            + head_weights[:, 1:2] * p_bin
            + head_weights[:, 2:3] * p_wave
        )
        prob_fused_hr, mix_conf = self._decode_probs(p_mix)
        hr_fused = (1.0 - self.direct_hr_blend) * prob_fused_hr + self.direct_hr_blend * hr_pred

        # Optical Cues for SpO2 & BP
        dc_r = torch.mean(x_channels[:, 0, :], dim=-1) + 1e-4
        ac_r = torch.std(x_channels[:, 0, :], dim=-1)
        dc_b = torch.mean(x_channels[:, 2, :], dim=-1) + 1e-4
        ac_b = torch.std(x_channels[:, 2, :], dim=-1)
        ror_rb = (ac_r / dc_r) / (ac_b / dc_b + 1e-4)

        dc_g = torch.mean(x_channels[:, 1, :], dim=-1) + 1e-4
        ac_g = torch.std(x_channels[:, 1, :], dim=-1)
        ror_rg = (ac_r / dc_r) / (ac_g / dc_g + 1e-4)

        vpg = waveform[:, 1:] - waveform[:, :-1] if T > 1 else torch.zeros_like(waveform)
        pos_frac = (vpg > 0).float().mean(dim=-1)
        w_norm = (waveform - waveform.mean(dim=-1, keepdim=True)) / (waveform.std(dim=-1, keepdim=True) + 1e-5)
        skew = torch.clamp((w_norm ** 3).mean(dim=-1), -3.0, 3.0) / 3.0
        phys_cues = torch.stack([ror_rb, ror_rg, pos_frac, skew], dim=-1)

        joint_in = torch.cat([fused_base, h_hr, phys_cues], dim=-1)
        spo2_out = self.spo2_head(joint_in)
        spo2_pred = torch.sigmoid(spo2_out[:, 0]) * 30.0 + 70.0

        bp_out = self.bp_head(joint_in)
        map_pred = torch.sigmoid(bp_out[:, 0]) * 75.0 + 60.0
        pp_pred = F.softplus(bp_out[:, 2]) + 18.0
        sbp_pred = torch.clamp(map_pred + (2.0 / 3.0) * pp_pred, 80.0, 210.0)
        dbp_pred = torch.clamp(map_pred - (1.0 / 3.0) * pp_pred, 40.0, 130.0)

        mean_dt = delta_t.mean(dim=-1) if delta_t is not None else torch.full((B,), 1.0 / 30.0, device=device)
        n_samples = torch.full((B,), float(T), device=device)
        if snr_linear is None:
            fft_mag = torch.abs(torch.fft.rfft(waveform - waveform.mean(dim=-1, keepdim=True), dim=-1))
            peak_p = (fft_mag.max(dim=-1).values ** 2) + 1e-6
            tot_p = (fft_mag ** 2).sum(dim=-1) + 1e-6
            snr_linear = torch.clamp(peak_p / torch.clamp(tot_p - peak_p, min=1e-5), 0.05, 50.0)

        crlb_hr_v, crlb_spo2_v, crlb_bp_v = self.crlb_floor.compute_crlb_var_tensor(
            snr_linear=snr_linear, n_samples=n_samples, mean_dt=mean_dt
        )
        hr_cal = self.crlb_floor(hr_out[:, 1], crlb_hr_v)
        spo2_cal = self.crlb_floor(spo2_out[:, 1], crlb_spo2_v)
        sbp_cal = self.crlb_floor(bp_out[:, 1], crlb_bp_v)
        dbp_cal = self.crlb_floor(bp_out[:, 3], crlb_bp_v)

        return {
            "waveform": waveform,
            "latent_z": z_hemo,
            "z_hemo": z_hemo,
            "z_tex": z_tex,
            "h_hr": h_hr,
            "zone_weights": zone_weights,
            "ssm_states": (h1_next, h2_next),
            "hr": {
                "pred": hr_pred,
                "fused": hr_fused,
                "spec_hr": spec_hr,
                "bin_hr": bin_hr,
                "wave_hr": wave_hr,
                "spec_conf": spec_conf,
                "bin_conf": bin_conf,
                "wave_conf": wave_conf,
                "mix_conf": mix_conf,
                "spec_logits": spec_logits,
                "bin_logits": bin_logits,
                "wave_logits": w_logits,
                "unc": hr_cal["std"],
                "var": hr_cal["var"],
                "crlb_var": crlb_hr_v,
            },
            "spo2": {"pred": spo2_pred, "unc": spo2_cal["std"], "var": spo2_cal["var"], "crlb_var": crlb_spo2_v},
            "sbp": {"pred": sbp_pred, "unc": sbp_cal["std"], "var": sbp_cal["var"], "crlb_var": crlb_bp_v},
            "dbp": {"pred": dbp_pred, "unc": dbp_cal["std"], "var": dbp_cal["var"], "crlb_var": crlb_bp_v},
        }

    @staticmethod
    def load_best_ensemble(
        ckpt_dir: Union[str, Path],
        device: Union[str, torch.device] = "cpu",
        ckpt_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[List["OmniPhysNet"], str, str]:
        """Load active champion cross-generation ensemble (v5.3: v3.1+v3.3+v4.0+v5.0+v5.1+v5.2) or best available fallback."""
        cdir = Path(ckpt_dir)
        dev_str = str(device)
        if ckpt_path is not None and Path(ckpt_path).exists():
            ck = Path(ckpt_path)
            m = OmniPhysNet.from_pretrained(str(ck), device=dev_str).eval()
            return [m], ck.stem, ck.name

        v52_folds = sorted(cdir.glob("omniphys_v52_fold*.pt"))
        v51_folds = sorted(cdir.glob("omniphys_v51_fold*.pt"))
        v5_folds = sorted(cdir.glob("omniphys_v5_fold*.pt"))
        v4_folds = sorted(cdir.glob("omniphys_v4_fold*.pt"))
        v33_folds = sorted(cdir.glob("omniphys_v33_fold*.pt"))
        v32_folds = sorted(cdir.glob("omniphys_v32_fold*.pt"))
        v3_folds = sorted(cdir.glob("omniphys_v3_fold*.pt"))
        v2_folds = sorted(cdir.glob("omniphys_v2_fold*.pt"))

        if (
            len(v52_folds) == 5
            and len(v51_folds) == 5
            and len(v5_folds) == 5
            and len(v4_folds) == 5
            and len(v33_folds) == 5
            and len(v3_folds) == 5
        ):
            eval_ckpts = v3_folds + v33_folds + v4_folds + v5_folds + v51_folds + v52_folds
            ver_label = "v5.3"
        elif len(v51_folds) == 5 and len(v5_folds) == 5 and len(v33_folds) == 5 and len(v3_folds) == 5:
            eval_ckpts = v3_folds + v33_folds + v5_folds + v51_folds + v52_folds
            ver_label = "v5.2"
        elif len(v5_folds) == 5 and len(v33_folds) == 5 and len(v3_folds) == 5:
            eval_ckpts = v3_folds + v33_folds + v5_folds
            ver_label = "v5.0"
        elif len(v4_folds) == 5 and len(v33_folds) == 5 and len(v3_folds) == 5:
            eval_ckpts = v3_folds + v33_folds + v4_folds
            ver_label = "v4.1"
        elif v52_folds:
            eval_ckpts = v52_folds
            ver_label = "v5.2"
        elif v51_folds:
            eval_ckpts = v51_folds
            ver_label = "v5.1"
        elif v5_folds:
            eval_ckpts = v5_folds
            ver_label = "v5.0"
        elif v4_folds:
            eval_ckpts = v4_folds
            ver_label = "v4.0"
        elif v32_folds:
            eval_ckpts = v32_folds
            ver_label = "v3.2"
        elif v3_folds:
            eval_ckpts = v3_folds
            ver_label = "v3.1"
        elif v2_folds:
            eval_ckpts = v2_folds
            ver_label = "v2.1"
        else:
            candidates = [
                cdir / "omniphys_v52_rank1_best.pt",
                cdir / "omniphys_v51_rank1_best.pt",
                cdir / "omniphys_v5_rank1_best.pt",
                cdir / "omniphys_v4_rank1_best.pt",
                cdir / "omniphys_v33_rank1_best.pt",
                cdir / "omniphys_v32_rank1_best.pt",
                cdir / "omniphys_v3_rank1_best.pt",
                cdir / "omniphys_v2_rank1_best.pt",
                cdir / "omniphys_round1_quality_best.pt",
                cdir / "omniphys_continuous_best.pt",
                cdir / "omniphys_round1_champion.pt",
                cdir / "omniphys_clinical_final.pt",
                cdir / "omniphys_clinical_best.pt",
                cdir / "omniphys_best.pt",
            ]
            eval_ckpts = [c for c in candidates if c.exists()][:1]
            ver_label = eval_ckpts[0].stem if eval_ckpts else "v4.1"

        models: List[OmniPhysNet] = []
        loaded_names: List[str] = []
        for ck in eval_ckpts:
            m = OmniPhysNet.from_pretrained(str(ck), device=dev_str).eval()
            models.append(m)
            loaded_names.append(ck.name)
        return models, ver_label, ", ".join(loaded_names)

    @staticmethod
    @torch.no_grad()
    def predict_ensemble_batch(
        models: List["OmniPhysNet"],
        x_channels: torch.Tensor,
        cond: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Inverse-variance + negative-entropy spectral certainty decoding across ensemble folds."""
        ref = models[0]
        target_bins = ref.hr_n_bins
        log_n = math.log(float(max(2, target_bins)))

        def _align_probs(p: torch.Tensor) -> torch.Tensor:
            if p.shape[-1] == target_bins:
                return p
            p_up = F.interpolate(p.unsqueeze(1), size=target_bins, mode="linear", align_corners=True).squeeze(1)
            return p_up / p_up.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        ps_list, pb_list, pw_list, w_list = [], [], [], []
        unc_sum, fused_sum, wave_sum = None, None, None

        for m in models:
            o = m(x_channels, cond=cond)
            hr_d = o["hr"]
            ps_list.append(_align_probs(F.softmax(hr_d["spec_logits"].float(), dim=-1)))
            pb_list.append(_align_probs(F.softmax(hr_d["bin_logits"].float(), dim=-1)))
            pw_list.append(_align_probs(F.softmax(hr_d["wave_logits"].float(), dim=-1)))
            w_list.append(1.0 / (hr_d["unc"].float() ** 2 + 1.0))

            unc_sum = hr_d["unc"].float() if unc_sum is None else (unc_sum + hr_d["unc"].float())
            fused_sum = hr_d["fused"].float() if fused_sum is None else (fused_sum + hr_d["fused"].float())
            w_raw = o["waveform"].float()
            w_norm = (w_raw - w_raw.mean(dim=-1, keepdim=True)) / (w_raw.std(dim=-1, keepdim=True) + 1e-6)
            wave_sum = w_norm if wave_sum is None else (wave_sum + w_norm)

        n_m = float(len(models))
        w_m = torch.stack(w_list, dim=0)
        w_m = w_m / w_m.sum(dim=0, keepdim=True).clamp(min=1e-8)

        ps = (w_m.unsqueeze(-1) * torch.stack(ps_list, dim=0)).sum(dim=0)
        pb = (w_m.unsqueeze(-1) * torch.stack(pb_list, dim=0)).sum(dim=0)
        pw = (w_m.unsqueeze(-1) * torch.stack(pw_list, dim=0)).sum(dim=0)

        hs = -(ps * torch.log(ps.clamp(min=1e-8))).sum(dim=-1) / log_n
        hb = -(pb * torch.log(pb.clamp(min=1e-8))).sum(dim=-1) / log_n
        hw = -(pw * torch.log(pw.clamp(min=1e-8))).sum(dim=-1) / log_n

        head_w = F.softmax(torch.stack([10.0 * (1.0 - hs), 4.0 * (1.0 - hb), 26.0 * (1.0 - hw)], dim=-1), dim=-1)
        p_cert = head_w[:, 0:1] * ps + head_w[:, 1:2] * pb + head_w[:, 2:3] * pw

        local_half = max(3, int(round(3.0 / max(1, ref.hr_bin_w))))
        hr_cert, _ = ref._decode_probs(p_cert, half=local_half)
        # Normalize spectral concentration over a +-6 BPM band across bin widths for calibrated routing.
        conf_half = max(3, int(round(6.0 / max(1, ref.hr_bin_w))))
        _, mix_conf = ref._decode_probs(p_cert, half=conf_half)
        unc_mean = unc_sum / n_m
        fused_mean = fused_sum / n_m

        wf = torch.clamp((hw - 0.80) / 0.12, 0.0, 0.30)
        hr_out = (1.0 - wf) * hr_cert + wf * fused_mean
        conf_out = torch.clamp(0.60 * mix_conf + 0.40 * (1.0 - unc_mean / 12.0), 0.10, 0.99)
        return {
            "hr": hr_out,
            "conf": conf_out,
            "mix_conf": mix_conf,
            "unc": unc_mean,
            "waveform": wave_sum / n_m,
            "wave_entropy": hw,
        }


class OmniPhysComprehensiveLoss(nn.Module):
    """
    Phase-Safe Multi-Task Physics, Spectral & Fairness Loss Matrix:
      1. Lag-tolerant Negative Pearson waveform loss (applied ONLY where real PPG exists)
      2. 71-Bin Gaussian KL losses across Spectral-Harmonic, Latent Bin, and Wave FFT heads
      3. Direct & Fused HR Huber losses
      4. Nyquist-normalized Harmonic Oscillator ODE residual + Cardiac Spectral Peak losses
      5. SiNC Bandwidth + Spectral Sparsity Entropy + Harmonic Comb + Fairness + CRLB NLL
    """

    def __init__(
        self,
        fs: float = 30.0,
        zeta: float = 0.15,
        f_low: float = 0.7,
        f_high: float = 3.0,
        max_lag: int = 5,
        lambda_pearson: float = 1.50,
        lambda_hr: float = 0.65,
        lambda_ode: float = 0.15,
        lambda_band: float = 0.25,
        lambda_entropy: float = 0.15,
        lambda_motion: float = 0.15,
        lambda_fairness: float = 0.25,
        lambda_unc: float = 0.05,
        lambda_comb: float = 0.25,
        lambda_km: float = 0.15,
        lambda_wk: float = 0.10,
        lambda_bins: float = 2.0,
        lambda_freq_target: float = 1.50,
        bin_sigma: float = 2.5,
        hr_bin_w: int = 2,
        lambda_octave: float = 0.0,
    ):
        super().__init__()
        self.fs = fs
        self.dt = 1.0 / fs
        self.zeta = zeta
        self.f_low = f_low
        self.f_high = f_high
        self.max_lag = int(max_lag)

        self.lambda_pearson = lambda_pearson
        self.lambda_hr = lambda_hr
        self.lambda_ode = lambda_ode
        self.lambda_band = lambda_band
        self.lambda_entropy = lambda_entropy
        self.lambda_motion = lambda_motion
        self.lambda_fairness = lambda_fairness
        self.lambda_unc = lambda_unc
        self.lambda_comb = lambda_comb
        self.lambda_km = lambda_km
        self.lambda_wk = lambda_wk
        self.lambda_bins = lambda_bins
        self.lambda_freq_target = lambda_freq_target
        self.bin_sigma = bin_sigma
        self.lambda_octave = lambda_octave
        self.register_buffer("bin_centres", torch.arange(40, 181, int(hr_bin_w)).float())

        self.km_prior = DifferentiableKubelkaMunkPrior()
        self.wk_prior = DifferentiableWindkesselPrior()

    @staticmethod
    def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        vx = x - torch.mean(x, dim=1, keepdim=True)
        vy = y - torch.mean(y, dim=1, keepdim=True)
        denom = torch.sqrt(torch.sum(vx * vx, dim=1) * torch.sum(vy * vy, dim=1) + 1e-6)
        return torch.sum(vx * vy, dim=1) / denom

    def negative_pearson_loss(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is not None and torch.sum(mask) < 0.5:
            return y_pred.new_tensor(0.0)
        if self.max_lag <= 0:
            per_sample = 1.0 - self._pearson_corr(y_pred, y_true)
        else:
            corrs = []
            T = y_pred.shape[1]
            for lag in range(-self.max_lag, self.max_lag + 1):
                if lag == 0:
                    px, py = y_pred, y_true
                elif lag > 0:
                    px, py = y_pred[:, :-lag], y_true[:, lag:]
                else:
                    k = -lag
                    px, py = y_pred[:, k:], y_true[:, : T - k]
                corrs.append(self._pearson_corr(px, py))
            best_corr, _ = torch.max(torch.stack(corrs, dim=1), dim=1)
            per_sample = 1.0 - best_corr

        if mask is not None:
            w = mask.float()
            return torch.sum(per_sample * w) / torch.sum(w).clamp(min=1.0)
        return torch.mean(per_sample)

    def spectral_losses(self, y_pred: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = y_pred.shape
        centered = y_pred - torch.mean(y_pred, dim=1, keepdim=True)
        hann = torch.hann_window(T, device=y_pred.device, dtype=y_pred.dtype).unsqueeze(0)
        n_fft = 1024
        psd = torch.abs(torch.fft.rfft(centered * hann, n=n_fft, dim=1)) ** 2
        freqs = torch.fft.rfftfreq(n_fft, d=self.dt).to(y_pred.device)

        in_band_mask = (freqs >= self.f_low) & (freqs <= self.f_high)
        psd_in = psd[:, in_band_mask]
        power_in = torch.sum(psd_in, dim=1)
        power_tot = torch.sum(psd, dim=1) + 1e-6

        loss_band = torch.mean(1.0 - (power_in / power_tot))
        p_band = psd_in / (power_in.unsqueeze(1) + 1e-6)
        num_bins = max(2, int(in_band_mask.sum().item()))
        entropy = -torch.sum(p_band * torch.log(p_band + 1e-8), dim=1) / math.log(num_bins)
        return loss_band, torch.mean(entropy)

    def ode_residual_loss(self, y_pred: torch.Tensor, gt_hr_bpm: torch.Tensor) -> torch.Tensor:
        if y_pred.shape[1] < 3:
            return y_pred.new_tensor(0.0)
        std = torch.std(y_pred, dim=1, keepdim=True) + 1e-6
        y_norm = (y_pred - torch.mean(y_pred, dim=1, keepdim=True)) / std
        dy = (y_norm[:, 2:] - y_norm[:, :-2]) / (2.0 * self.dt)
        ddy = (y_norm[:, 2:] - 2.0 * y_norm[:, 1:-1] + y_norm[:, :-2]) / (self.dt * self.dt)
        y_mid = y_norm[:, 1:-1]
        omega_0 = (2.0 * math.pi * (gt_hr_bpm.detach() / 60.0)).unsqueeze(1)
        omega_nyq = math.pi * self.fs
        res = (ddy + 2.0 * self.zeta * omega_0 * dy + (omega_0 * omega_0) * y_mid) / (omega_nyq * omega_nyq)
        return torch.mean(res * res)

    def freq_target_loss(self, y_pred: torch.Tensor, gt_hr_bpm: torch.Tensor) -> torch.Tensor:
        centered = y_pred - torch.mean(y_pred, dim=1, keepdim=True)
        hann = torch.hann_window(y_pred.shape[1], device=y_pred.device, dtype=y_pred.dtype).unsqueeze(0)
        psd = torch.abs(torch.fft.rfft(centered * hann, n=1024, dim=1)) ** 2
        freqs = torch.fft.rfftfreq(1024, d=self.dt).to(y_pred.device)
        in_band = (freqs >= self.f_low) & (freqs <= self.f_high)
        psd_in = psd[:, in_band]
        p_band = psd_in / (torch.sum(psd_in, dim=1, keepdim=True) + 1e-6)
        band_freqs = freqs[in_band].unsqueeze(0)
        target_f = (gt_hr_bpm.detach() / 60.0).unsqueeze(1)
        target_mask = (torch.abs(band_freqs - target_f) <= 0.12).to(y_pred.dtype)
        return torch.mean(1.0 - torch.sum(p_band * target_mask, dim=1))

    def soft_bin_kl_loss(self, logits: torch.Tensor, gt_hr_bpm: torch.Tensor) -> torch.Tensor:
        cen = self.bin_centres.to(logits.device)
        d = (gt_hr_bpm.detach().unsqueeze(-1) - cen) ** 2
        p_true = torch.exp(-d / (2.0 * self.bin_sigma * self.bin_sigma))
        p_true = p_true / p_true.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_p = F.log_softmax(logits.float(), dim=-1)
        return F.kl_div(log_p, p_true, reduction="batchmean")

    def octave_suppression_loss(self, logits: torch.Tensor, gt_hr_bpm: torch.Tensor) -> torch.Tensor:
        """Directly penalizes posterior probability mass placed at 0.5x or 2.0x harmonic aliases."""
        probs = F.softmax(logits.float(), dim=-1)
        cen = self.bin_centres.to(logits.device).unsqueeze(0)
        gt = gt_hr_bpm.detach().unsqueeze(1)
        m2f = (torch.abs(cen - 2.0 * gt) <= 4.0) & (2.0 * gt <= 178.0)
        mhf = (torch.abs(cen - 0.5 * gt) <= 4.0) & (0.5 * gt >= 42.0)
        return torch.mean(torch.sum(probs * (m2f | mhf).float(), dim=1))

    def motion_decorrelation_loss(self, y_pred: torch.Tensor, head_velocity: Optional[torch.Tensor]) -> torch.Tensor:
        if head_velocity is None or head_velocity.shape[1] != y_pred.shape[1]:
            return y_pred.new_tensor(0.0)
        return torch.mean(torch.abs(self._pearson_corr(y_pred, head_velocity)))

    def fairness_loss(self, hr_err: torch.Tensor, strata: torch.Tensor) -> torch.Tensor:
        unique_s = torch.unique(strata)
        if len(unique_s) < 2:
            return hr_err.new_tensor(0.0)
        stratum_means = [torch.mean(hr_err[strata == s]) for s in unique_s if torch.sum(strata == s) > 0]
        if len(stratum_means) < 2:
            return hr_err.new_tensor(0.0)
        stacked = torch.stack(stratum_means)
        return torch.std(stacked) + 0.5 * (torch.max(stacked) - torch.min(stacked))

    def harmonic_comb_loss(self, y_pred: torch.Tensor, gt_hr_bpm: torch.Tensor) -> torch.Tensor:
        B = y_pred.shape[0]
        f0 = (gt_hr_bpm / 60.0).view(B, 1)
        fft_vals = torch.abs(torch.fft.rfft(y_pred, n=1024, dim=1))
        freqs = torch.fft.rfftfreq(1024, d=self.dt).to(y_pred.device)
        loss_comb = y_pred.new_tensor(0.0)
        tot_power = torch.sum(fft_vals, dim=1) + 1e-6
        for harmonic, weight in [(1.0, 1.0), (2.0, 0.5), (3.0, 0.25)]:
            idx = torch.argmin(torch.abs(freqs.unsqueeze(0) - harmonic * f0), dim=1)
            peak_power = fft_vals[torch.arange(B, device=y_pred.device), idx]
            loss_comb = loss_comb + weight * torch.mean(1.0 - (peak_power / tot_power))
        return loss_comb / 1.75

    def forward(
        self,
        preds: Dict[str, Any],
        gt_wave: Optional[torch.Tensor] = None,
        gt_hr: Optional[torch.Tensor] = None,
        head_vel: Optional[torch.Tensor] = None,
        strata: Optional[torch.Tensor] = None,
        has_real_wave: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = preds["waveform"].device
        y_pred = preds["waveform"]
        losses: Dict[str, torch.Tensor] = {}
        total = y_pred.new_tensor(0.0)

        # 1. Phase-safe Pearson loss (only real contact PPG waveforms, or all if unflagged)
        if gt_wave is not None and gt_wave.shape == y_pred.shape:
            l_pearson = self.negative_pearson_loss(y_pred, gt_wave, mask=has_real_wave)
            losses["loss_pearson"] = l_pearson
            total = total + self.lambda_pearson * l_pearson

        # 2. Direct, Fused, and 71-Bin Multi-Head HR Losses
        if gt_hr is not None:
            hr_pred = preds["hr"]["pred"]
            hr_fused = preds["hr"].get("fused", hr_pred)
            hr_err = F.smooth_l1_loss(hr_pred, gt_hr, beta=1.0, reduction="none")
            fused_err = F.smooth_l1_loss(hr_fused, gt_hr, beta=1.0, reduction="none")
            losses["loss_hr"] = torch.mean(hr_err)
            losses["loss_fused_hr"] = torch.mean(fused_err)
            total = total + self.lambda_hr * (0.4 * torch.mean(hr_err) + 0.6 * torch.mean(fused_err))

            if "spec_logits" in preds["hr"]:
                l_spec = self.soft_bin_kl_loss(preds["hr"]["spec_logits"], gt_hr)
                losses["loss_spec_bins"] = l_spec
                total = total + 1.25 * self.lambda_bins * l_spec
            if "bin_logits" in preds["hr"]:
                l_bins = self.soft_bin_kl_loss(preds["hr"]["bin_logits"], gt_hr)
                losses["loss_bins"] = l_bins
                total = total + self.lambda_bins * l_bins
            if "wave_logits" in preds["hr"]:
                l_wbins = self.soft_bin_kl_loss(preds["hr"]["wave_logits"], gt_hr)
                losses["loss_wave_bins"] = l_wbins
                total = total + 1.0 * self.lambda_bins * l_wbins

            if self.lambda_octave > 0.0 and "spec_logits" in preds["hr"]:
                l_oct = self.octave_suppression_loss(preds["hr"]["spec_logits"], gt_hr)
                if "bin_logits" in preds["hr"]:
                    l_oct = 0.5 * (l_oct + self.octave_suppression_loss(preds["hr"]["bin_logits"], gt_hr))
                losses["loss_octave"] = l_oct
                total = total + self.lambda_octave * l_oct

            l_ode = self.ode_residual_loss(y_pred, gt_hr)
            losses["loss_ode"] = l_ode
            total = total + self.lambda_ode * l_ode

            l_comb = self.harmonic_comb_loss(y_pred, gt_hr)
            losses["loss_comb"] = l_comb
            total = total + self.lambda_comb * l_comb

            l_ftarg = self.freq_target_loss(y_pred, gt_hr)
            losses["loss_freq_target"] = l_ftarg
            total = total + self.lambda_freq_target * l_ftarg

            if strata is not None:
                l_fair = self.fairness_loss(fused_err, strata)
                losses["loss_fairness"] = l_fair
                total = total + self.lambda_fairness * l_fair

            hr_var = preds["hr"]["var"]
            sq_err = (hr_pred - gt_hr) ** 2
            l_unc = torch.mean((sq_err / (2.0 * hr_var + 1e-6)) + 0.5 * torch.log(hr_var + 1e-6))
            losses["loss_unc"] = l_unc
            total = total + self.lambda_unc * l_unc

        l_band, l_entropy = self.spectral_losses(y_pred)
        losses["loss_band"] = l_band
        losses["loss_entropy"] = l_entropy
        total = total + self.lambda_band * l_band + self.lambda_entropy * l_entropy

        if head_vel is not None:
            l_motion = self.motion_decorrelation_loss(y_pred, head_vel)
            losses["loss_motion"] = l_motion
            total = total + self.lambda_motion * l_motion

        losses["loss_total"] = total
        return losses
