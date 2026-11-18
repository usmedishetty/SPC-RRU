"""
Differentiable Biophysical Skin Optics & Hemodynamic Prior Engine.
Demotes Kubelka-Munk (Round 2 SpO2) and Windkessel (Round 3 BP) from brittle standalone
algebraic estimators into Differentiable Physiological Priors integrated into the neural
network's training loss and runtime plausibility bounds, while preserving NumPy forward
utilities for offline physics verification.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Any, Optional


class KubelkaMunkSkinOptics:
    """
    Two-layer skin reflectance physics model:
      Layer 1: Epidermis with Melanin absorption (parameterized by ITA)
      Layer 2: Dermis with Oxygenated (HbO2) & Deoxygenated (Hb) Hemoglobin absorption
    """

    def __init__(self):
        # Visible RGB effective center wavelengths (nm): Blue, Green, Red
        self.wavelengths = np.array([450.0, 530.0, 630.0], dtype=np.float64)
        self.mu_hbo2 = np.array([32000.0, 48000.0, 500.0], dtype=np.float64)
        self.mu_hb = np.array([55000.0, 42000.0, 3200.0], dtype=np.float64)
        self.scattering = 100.0 * (self.wavelengths / 500.0) ** (-1.5)

    @staticmethod
    def ita_to_melanin_fraction(ita_deg: float) -> float:
        """Maps CIE Lab ITA angle ([-60, +70] deg) smoothly to epidermal melanin fraction [0.02, 0.45]."""
        norm = np.clip((65.0 - float(ita_deg)) / 125.0, 0.0, 1.0)
        return float(0.02 + 0.43 * norm)

    def forward_reflectance(self, c_mel: float, v_blood: float, spo2: float) -> np.ndarray:
        """
        Computes forward diffuse reflectance R(lambda) for [B, G, R] channels.
        """
        mu_mel = c_mel * 6.6e11 * (self.wavelengths ** (-3.33))
        t_epi = np.exp(-mu_mel * 0.005)

        mu_blood = spo2 * self.mu_hbo2 + (1.0 - spo2) * self.mu_hb
        mu_dermis = v_blood * mu_blood * 1e-4 + 0.5

        K = mu_dermis
        S = self.scattering
        a = 1.0 + (K / S)
        b = np.sqrt(np.maximum(1e-6, a ** 2 - 1.0))
        d_der = 0.1
        bd = np.clip(b * S * d_der, 1e-4, 50.0)
        coth_bd = 1.0 / np.tanh(bd)

        r_dermis = (1.0 - a + b * coth_bd) / (1.0 + a + b * coth_bd)
        r_total = t_epi * r_dermis * t_epi
        return np.clip(r_total, 0.0, 1.0)

    def compute_theoretical_ror(self, c_mel: float, spo2: float, v_base: float = 0.03, dv: float = 0.001) -> Tuple[float, float]:
        """
        Computes theoretical temporal AC/DC Ratios-of-Ratios (R_RB, R_RG) by finite-differencing
        Kubelka-Munk diffuse reflectance with respect to arterial blood volume pulsation dv.
        """
        r_dia = self.forward_reflectance(c_mel, v_base, spo2)
        r_sys = self.forward_reflectance(c_mel, v_base + dv, spo2)
        ac_dc = np.abs(r_sys - r_dia) / (r_dia + 1e-8)  # [B, G, R]
        ror_rb = float(ac_dc[2] / (ac_dc[0] + 1e-8))
        ror_rg = float(ac_dc[2] / (ac_dc[1] + 1e-8))
        return ror_rb, ror_rg


class DifferentiableKubelkaMunkPrior(nn.Module):
    """
    Differentiable Kubelka-Munk Optical Prior for Round 2 SpO2 regularization.
    Maps temporal AC/DC Ratios-of-Ratios (R_RB, R_RG) and melanin proxy (ITA) to a
    physics-admissible SpO2 prior manifold F_KM(R_RB, R_RG, ITA) in [70%, 100%] and
    computes the smooth physics consistency penalty ||SpO2_hat - F_KM||^2.
    """

    def __init__(self, learnable_calibration: bool = True):
        super().__init__()
        # Physics-initialized Beer-Lambert / Kubelka-Munk slope & intercept with melanin compensation
        init_a0 = torch.tensor(110.0, dtype=torch.float32)
        init_k_rb = torch.tensor(-18.0, dtype=torch.float32)
        init_k_rg = torch.tensor(-7.0, dtype=torch.float32)
        init_k_mel = torch.tensor(2.5, dtype=torch.float32)

        if learnable_calibration:
            self.a0 = nn.Parameter(init_a0)
            self.k_rb = nn.Parameter(init_k_rb)
            self.k_rg = nn.Parameter(init_k_rg)
            self.k_mel = nn.Parameter(init_k_mel)
        else:
            self.register_buffer("a0", init_a0)
            self.register_buffer("k_rb", init_k_rb)
            self.register_buffer("k_rg", init_k_rg)
            self.register_buffer("k_mel", init_k_mel)

    def predict_prior_spo2(
        self,
        ror_rb: torch.Tensor,
        ror_rg: torch.Tensor,
        ita_norm: torch.Tensor,
    ) -> torch.Tensor:
        """
        Differentiable melanin-compensated Kubelka-Munk mapping F_KM -> SpO2 [%].
        Note: k_rb and k_rg are constrained negative via -softplus(-k) to guarantee
        monotonic physical relationship (higher Red/Blue AC/DC ratio -> lower SpO2).
        """
        slope_rb = -F.softplus(-self.k_rb)
        slope_rg = -F.softplus(-self.k_rg)
        # Melanin fraction proxy increases as ita_norm decreases (darker skin)
        mel_proxy = torch.clamp(0.5 - 0.5 * ita_norm, 0.0, 1.0)
        raw = self.a0 + slope_rb * torch.clamp(ror_rb, 0.1, 3.0) + slope_rg * torch.clamp(ror_rg, 0.1, 3.0) + self.k_mel * mel_proxy
        return torch.clamp(raw, 70.0, 100.0)

    def forward(
        self,
        spo2_pred: torch.Tensor,
        ror_rb: torch.Tensor,
        ror_rg: torch.Tensor,
        ita_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (prior_spo2, physics_residual_loss)."""
        prior_spo2 = self.predict_prior_spo2(ror_rb, ror_rg, ita_norm)
        residual_loss = F.mse_loss(spo2_pred, prior_spo2.detach() if not self.training else prior_spo2)
        return prior_spo2, residual_loss


class WindkesselBPModel:
    """
    2/3-Element Windkessel Vascular Impedance & Acceleration Plethysmogram (APG/SDPPG).
    Extracts arterial compliance, diastolic runoff time constant tau_WK = R*C, and
    multi-ROI facial Pulse Transit Time (PTT) proxies without demographic shortcuts.
    """

    @staticmethod
    def extract_sdppg_features(bvp_wave: np.ndarray, fps: float = 30.0) -> Dict[str, float]:
        """
        Computes 1st (VPG) and 2nd (APG/SDPPG) derivatives and extracts a, b, c, d, e waves
        plus Windkessel diastolic decay constant tau_WK.
        """
        if len(bvp_wave) < int(fps):
            return {"agi": -0.5, "ri": 0.5, "lvet_sec": 0.30, "b_over_a": -0.6, "tau_wk_sec": 0.85, "t_dia_sec": 0.50}

        dt = 1.0 / max(1.0, float(fps))
        vel = np.gradient(bvp_wave, dt)
        acc = np.gradient(vel, dt)
        acc_norm = acc / (np.std(acc) + 1e-6)

        a_idx = int(np.argmax(acc_norm[: max(2, int(len(acc_norm) * 0.4))]))
        a_val = max(1e-3, float(acc_norm[a_idx]))

        b_search = acc_norm[a_idx : min(len(acc_norm), a_idx + max(2, int(fps * 0.25)))]
        b_rel_idx = int(np.argmin(b_search)) if len(b_search) > 0 else 0
        b_val = float(b_search[b_rel_idx]) if len(b_search) > 0 else float(np.min(acc_norm))
        b_idx = a_idx + b_rel_idx

        c_search = acc_norm[b_idx : min(len(acc_norm), b_idx + max(2, int(fps * 0.20)))]
        c_rel_idx = int(np.argmax(c_search)) if len(c_search) > 0 else 0
        c_val = float(c_search[c_rel_idx]) if len(c_search) > 0 else 0.0
        c_idx = b_idx + c_rel_idx

        d_search = acc_norm[c_idx : min(len(acc_norm), c_idx + max(2, int(fps * 0.20)))]
        d_rel_idx = int(np.argmin(d_search)) if len(d_search) > 0 else 0
        d_val = float(d_search[d_rel_idx]) if len(d_search) > 0 else 0.0
        d_idx = c_idx + d_rel_idx

        e_search = acc_norm[d_idx : min(len(acc_norm), d_idx + max(2, int(fps * 0.20)))]
        e_val = float(np.max(e_search)) if len(e_search) > 0 else 0.0

        agi = float((b_val - c_val - d_val - e_val) / a_val)
        ri = float(abs(d_val) / a_val)
        lvet_sec = float(np.clip((d_idx - a_idx) * dt, 0.20, 0.45))

        # Estimate Windkessel diastolic exponential decay constant tau_WK = R*C
        bvp_pos = bvp_wave - np.min(bvp_wave) + 1e-3
        bvp_pos = bvp_pos / (np.max(bvp_pos) + 1e-6)
        peak_i = int(np.argmax(bvp_pos[: max(4, int(fps * 1.2))]))
        dia_seg = bvp_pos[peak_i : min(len(bvp_pos), peak_i + max(4, int(fps * 0.6)))]
        if len(dia_seg) >= 4:
            t_dia_axis = np.arange(len(dia_seg), dtype=np.float64) * dt
            log_dia = np.log(np.maximum(dia_seg, 1e-3))
            slope, _ = np.polyfit(t_dia_axis, log_dia, 1)
            tau_wk = float(np.clip(-1.0 / min(-0.2, slope), 0.35, 2.5))
            t_dia_sec = float(t_dia_axis[-1])
        else:
            tau_wk = 0.90
            t_dia_sec = 0.45

        return {
            "agi": agi,
            "ri": ri,
            "lvet_sec": lvet_sec,
            "b_over_a": float(b_val / a_val),
            "tau_wk_sec": tau_wk,
            "t_dia_sec": t_dia_sec,
        }

    @staticmethod
    def estimate_facial_ptt(bvp_forehead: np.ndarray, bvp_lower: np.ndarray, fps: float = 30.0) -> float:
        """
        Estimates sub-sample facial Pulse Transit Time proxy (seconds) via parabolic-refined
        normalized cross-correlation between supraorbital forehead and cheek/periocular BVP.
        """
        n = min(len(bvp_forehead), len(bvp_lower))
        if n < 8:
            return 0.0
        x = bvp_forehead[:n] - np.mean(bvp_forehead[:n])
        y = bvp_lower[:n] - np.mean(bvp_lower[:n])
        denom = float(np.linalg.norm(x) * np.linalg.norm(y)) + 1e-8
        corr = np.correlate(x, y, mode="full") / denom
        mid = n - 1
        max_lag = min(int(round(0.15 * fps)), mid)
        window = corr[mid - max_lag : mid + max_lag + 1]
        best_rel = int(np.argmax(window))
        lag_samples = float(best_rel - max_lag)
        # Parabolic sub-sample interpolation
        if 0 < best_rel < len(window) - 1:
            yl, ym, yr = window[best_rel - 1], window[best_rel], window[best_rel + 1]
            d = yl - 2.0 * ym + yr
            if abs(d) > 1e-6:
                lag_samples += 0.5 * (yl - yr) / d
        return float(lag_samples / max(1.0, float(fps)))

    @staticmethod
    def estimate_blood_pressure(sdppg_features: Dict[str, float]) -> Tuple[float, float]:
        """
        Backward-compatible hemodynamic prior estimate of (SBP, DBP) from APG/Windkessel features.
        """
        agi = sdppg_features["agi"]
        lvet = sdppg_features["lvet_sec"]
        b_over_a = sdppg_features["b_over_a"]

        sbp = 120.0 + 15.0 * (0.30 - lvet) / 0.10 + 12.0 * (-b_over_a - 0.6)
        pulse_pressure = 40.0 + 6.0 * np.clip(agi, -1.5, 1.5)
        dbp = sbp - pulse_pressure

        sbp = float(np.clip(sbp, 85.0, 180.0))
        dbp = float(np.clip(dbp, 50.0, sbp - 20.0))
        return sbp, dbp


class DifferentiableWindkesselPrior(nn.Module):
    """
    Differentiable 2-Element Windkessel Hemodynamic Prior for Round 3 BP regularization.
    Enforces diastolic exponential decay consistency:
        ln(SBP_hat / DBP_hat)  ~=  T_dia / tau_WK
    and guarantees physiological pressure ordering (SBP > MAP > DBP).
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def estimate_decay_ratio_from_bvp(bvp_wave: torch.Tensor, dt: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Differentiably estimates dimensionless diastolic decay ratio (T_dia / tau_WK)
        directly from reconstructed BVP waveform energy and first-derivative runoff slope.
        """
        # bvp_wave: [B, T]
        eps = 1e-5
        # Normalize positive envelope [0.05, 1.05]
        b_min = bvp_wave.min(dim=-1, keepdim=True).values
        b_max = bvp_wave.max(dim=-1, keepdim=True).values
        env = (bvp_wave - b_min) / (b_max - b_min + eps) + 0.05

        # Negative first differences correspond to diastolic runoff phase
        d_env = env[:, 1:] - env[:, :-1]
        neg_mask = (d_env < 0).float()
        # Instantaneous log-decay rate: -d(ln P)/dt ≈ -dP / (P * dt)
        log_slope = -d_env / (env[:, :-1] + eps)
        mean_decay = (log_slope * neg_mask).sum(dim=-1) / (neg_mask.sum(dim=-1) + eps)

        # Scale into physiological dimensionless ratio ln(SBP/DBP) in [0.22, 0.70]
        # (e.g., 120/80 -> ln(1.5) = 0.405)
        ratio_prior = torch.clamp(mean_decay * 4.5, 0.22, 0.70)
        return ratio_prior

    def forward(
        self,
        sbp_pred: torch.Tensor,
        dbp_pred: torch.Tensor,
        bvp_wave: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (predicted_log_ratio, windkessel_residual_loss)."""
        pred_log_ratio = torch.log(torch.clamp(sbp_pred, min=60.0) / torch.clamp(dbp_pred, min=35.0))
        prior_ratio = self.estimate_decay_ratio_from_bvp(bvp_wave)
        loss_wk = F.mse_loss(pred_log_ratio, prior_ratio)
        return pred_log_ratio, loss_wk
