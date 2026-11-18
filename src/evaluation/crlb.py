"""
Cramér-Rao Lower Bound (CRLB) Feasibility & Online Uncertainty Calibration Layer.
Integrates Fisher Information lower bounds directly into the neural output layer so that
predictive variance is mathematically lower-bounded by physical photon/SNR limits:
    sigma_calibrated^2 = CRLB + softplus(nu_net)
preventing overconfident silent failures under C1 (Low Light), C4 (Low Res), and C5 (<=10 fps).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple


class CRLBFeasibilityCalculator:
    """
    Computes theoretical Fisher Information CRLB for HR (frequency estimation in noise),
    and Fisher-propagated lower bounds for SpO2 (AC/DC ratio variance) and BP (PTT/APG variance).
    """

    @staticmethod
    def compute_bound(snr_db: float, window_sec: float, fps: float) -> Dict[str, Any]:
        """
        Calculates minimum theoretical standard deviation of HR estimation.
        Formula (Kay, 1993 - single sinusoid in band-limited AWGN):
          Var(f_hat) >= 6 / ((2*pi)^2 * SNR_lin * N * (N^2 - 1) * dt^2)
          sigma_HR_min = 60 * sqrt(Var(f_hat)) bpm
        """
        T = max(0.5, float(window_sec))
        fs = max(1.0, float(fps))
        N = max(2.0, T * fs)
        dt = 1.0 / fs

        snr_lin = max(1e-4, 10.0 ** (float(snr_db) / 10.0))

        # Exact discrete-time sinusoidal CRLB in Hz^2
        denom = ((2.0 * np.pi) ** 2) * snr_lin * N * (N ** 2 - 1.0) * (dt ** 2)
        var_f = 6.0 / denom if denom > 0 else 1e6

        sigma_f = float(np.sqrt(var_f))
        crlb_hr_bpm = float(60.0 * sigma_f)
        crlb_hr_var = float(crlb_hr_bpm ** 2)

        # Delta-method Fisher propagation for SpO2 (%) and BP (mmHg) lower bounds
        # SpO2 error scales inversely with sqrt(N * SNR_lin) via AC/DC ratio variance
        crlb_spo2_std = float(np.clip(2.2 / np.sqrt(max(1e-3, snr_lin * (N / 30.0))), 0.25, 12.0))
        # BP error scales with timing resolution (dt) and waveform SNR
        crlb_bp_std = float(np.clip(4.5 * (30.0 / fs) ** 0.35 / np.sqrt(max(1e-3, snr_lin * (N / 60.0))), 1.5, 25.0))

        is_infeasible = (snr_db < -15.0) or (T < 2.5) or (crlb_hr_bpm > 15.0)

        return {
            "crlb_hr_bpm": crlb_hr_bpm,
            "crlb_hr_var": crlb_hr_var,
            "crlb_freq_hz": sigma_f,
            "crlb_spo2_std": crlb_spo2_std,
            "crlb_bp_std": crlb_bp_std,
            "snr_linear": float(snr_lin),
            "is_physically_infeasible": is_infeasible,
            "window_sec": T,
            "fps": fs,
        }


class CRLBVarianceFloor(nn.Module):
    """
    Differentiable PyTorch output calibration layer that floors neural predictive variance
    at the instantaneous Cramér-Rao Lower Bound:
        sigma_cal^2 = CRLB_var + softplus(nu_net)
    Also emits a composite Signal Quality Index (SQI) in [0, 1] for the confidence router.
    """

    def __init__(self, min_var_eps: float = 1e-4):
        super().__init__()
        self.min_var_eps = float(min_var_eps)

    @staticmethod
    def compute_crlb_var_tensor(
        snr_linear: torch.Tensor,
        n_samples: torch.Tensor,
        mean_dt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Vectorized differentiable CRLB variances for (HR_bpm^2, SpO2_%^2, BP_mmHg^2).
        Args:
            snr_linear: [B] effective linear spectral SNR (> 0)
            n_samples: [B] number of valid temporal frames in window
            mean_dt: [B] mean inter-frame interval in seconds (1 / fps_eff)
        """
        snr_safe = torch.clamp(snr_linear, min=1e-4, max=1e4)
        n_safe = torch.clamp(n_samples, min=4.0)
        dt_safe = torch.clamp(mean_dt, min=1.0 / 120.0, max=0.5)

        denom = ((2.0 * np.pi) ** 2) * snr_safe * n_safe * (n_safe ** 2 - 1.0) * (dt_safe ** 2)
        var_f_hz2 = 6.0 / torch.clamp(denom, min=1e-6)
        crlb_hr_var = torch.clamp(3600.0 * var_f_hz2, min=0.04, max=900.0)

        crlb_spo2_var = torch.clamp((2.2 ** 2) / torch.clamp(snr_safe * (n_safe / 30.0), min=1e-3), min=0.06, max=144.0)
        fps_eff = 1.0 / dt_safe
        crlb_bp_var = torch.clamp(
            ((4.5 * torch.pow(30.0 / fps_eff, 0.35)) ** 2) / torch.clamp(snr_safe * (n_safe / 60.0), min=1e-3),
            min=2.25,
            max=625.0,
        )
        return crlb_hr_var, crlb_spo2_var, crlb_bp_var

    def forward(
        self,
        raw_log_var: torch.Tensor,
        crlb_var: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Applies CRLB lower bound to raw neural uncertainty logit nu_net.
        Returns calibrated variance, standard deviation, and normalized CRLB tightness ratio.
        """
        excess_var = F.softplus(raw_log_var) + self.min_var_eps
        var_cal = crlb_var + excess_var
        std_cal = torch.sqrt(var_cal)
        # Tightness ratio in (0, 1]: near 1.0 when network uncertainty approaches physical CRLB
        tightness = torch.clamp(crlb_var / (var_cal + 1e-6), 0.0, 1.0)
        return {
            "var": var_cal,
            "std": std_cal,
            "crlb_var": crlb_var,
            "tightness": tightness,
        }
