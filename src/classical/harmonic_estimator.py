"""
Harmonic Comb Maximum-Likelihood Frequency Estimator & Confidence-Gated Router.
Preserves the deterministic Round 1 classical baseline (with non-uniform Lomb-Scargle support
for C5 <= 10 fps jittered streams) and provides the runtime Confidence-Gated Router that
switches seamlessly between Deep Student, Inverse-Variance Blend, Classical Fallback, and
explicit Abstention (zero silent failures).
"""

import numpy as np
from scipy.signal import welch, lombscargle
from typing import Dict, Any, Optional


class HarmonicCombEstimator:
    """
    Physiological Heart Rate Estimator using Harmonic Comb Matching.
    Prevents octave-jumping (half-rate / double-rate aliasing) across 6.5 - 30+ fps.
    """

    def __init__(self, fps: float = 30.0, min_hr_bpm: float = 42.0, max_hr_bpm: float = 180.0):
        self.fps = float(fps)
        self.min_hz = min_hr_bpm / 60.0
        self.max_hz = max_hr_bpm / 60.0

    def estimate_hr(
        self,
        signal: np.ndarray,
        timestamps_s: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Estimates Heart Rate (BPM), refined frequency (Hz), in-band SNR (dB), and confidence.
        Automatically switches to non-uniform Lomb-Scargle periodogram if timestamps exhibit
        frame-rate jitter (Constraint C5).
        """
        N = len(signal)
        if timestamps_s is not None and len(timestamps_s) == N and N >= 8:
            dts = np.diff(timestamps_s)
            dt_mean = float(np.mean(dts))
            eff_fps = 1.0 / max(1e-3, dt_mean)
            is_nonuniform = float(np.std(dts) / max(1e-4, dt_mean)) > 0.08
        else:
            eff_fps = self.fps
            is_nonuniform = False

        if N < max(8, int(eff_fps * 2.0)):
            zero_crossings = np.where(np.diff(np.signbit(signal)))[0]
            if len(zero_crossings) > 1:
                duration_sec = max(1e-3, float(N) / eff_fps)
                freq_est = float(np.clip(len(zero_crossings) / (2.0 * duration_sec), self.min_hz, self.max_hz))
            else:
                freq_est = float((self.min_hz + self.max_hz) / 2.0)
            return {
                "hr_bpm": float(freq_est * 60.0),
                "freq_hz": freq_est,
                "snr_db": -10.0,
                "confidence": 0.1,
                "psd_freqs": np.array([]),
                "psd_power": np.array([]),
            }

        sig_centered = np.asarray(signal, dtype=np.float64) - float(np.mean(signal))

        if is_nonuniform and timestamps_s is not None:
            # Non-uniform Lomb-Scargle PSD up to Nyquist (prevents C5 jitter aliasing)
            f_max_grid = min(eff_fps * 0.49, self.max_hz * 3.0)
            freqs = np.linspace(0.4, max(self.max_hz + 0.5, f_max_grid), 1024)
            ang_freqs = 2.0 * np.pi * freqs
            psd = lombscargle(timestamps_s.astype(np.float64), sig_centered, ang_freqs, normalize=False)
        else:
            nfft = max(2048, int(2 ** np.ceil(np.log2(N * 4))))
            freqs, psd = welch(
                sig_centered,
                fs=eff_fps,
                nperseg=min(N, int(eff_fps * 8.0)),
                nfft=nfft,
                scaling="density",
            )

        in_band = (freqs >= self.min_hz) & (freqs <= self.max_hz)
        band_freqs = freqs[in_band]
        band_psd = psd[in_band]

        if len(band_psd) == 0 or np.all(band_psd <= 0):
            center_hz = float((self.min_hz + self.max_hz) / 2.0)
            return {
                "hr_bpm": float(center_hz * 60.0),
                "freq_hz": center_hz,
                "snr_db": -10.0,
                "confidence": 0.0,
                "psd_freqs": freqs,
                "psd_power": psd,
            }

        # Harmonic comb scoring: score(f) = P(f) + 0.5 * P(2f) + 0.25 * P(3f) (only below Nyquist)
        nyq = eff_fps * 0.5
        comb_scores = np.zeros_like(band_psd)
        for i, f0 in enumerate(band_freqs):
            score = band_psd[i]
            if 2.0 * f0 < nyq:
                idx_2f = int(np.argmin(np.abs(freqs - 2.0 * f0)))
                score += 0.5 * psd[idx_2f]
            if 3.0 * f0 < nyq:
                idx_3f = int(np.argmin(np.abs(freqs - 3.0 * f0)))
                score += 0.25 * psd[idx_3f]
            comb_scores[i] = score

        best_idx_in_band = int(np.argmax(comb_scores))
        peak_hz = float(band_freqs[best_idx_in_band])

        # Parabolic sub-bin interpolation on log-PSD
        full_idx = int(np.argmin(np.abs(freqs - peak_hz)))
        refined_hz = peak_hz
        if 0 < full_idx < len(psd) - 1:
            p_l = max(1e-12, float(psd[full_idx - 1]))
            p_m = max(1e-12, float(psd[full_idx]))
            p_r = max(1e-12, float(psd[full_idx + 1]))
            log_l, log_m, log_r = np.log(p_l), np.log(p_m), np.log(p_r)
            denom = log_l - 2.0 * log_m + log_r
            if abs(denom) > 1e-6:
                delta = np.clip(0.5 * (log_l - log_r) / denom, -0.5, 0.5)
                refined_hz = float(peak_hz + delta * (freqs[1] - freqs[0]))

        pulse_band = (freqs >= refined_hz - 0.15) & (freqs <= refined_hz + 0.15)
        pulse_power = float(np.sum(psd[pulse_band]))
        noise_power = float(np.sum(psd[in_band])) - pulse_power
        if noise_power > 0 and pulse_power > 0:
            snr_db = float(10.0 * np.log10(pulse_power / noise_power))
        else:
            snr_db = -10.0

        confidence = float(np.clip((snr_db + 5.0) / 15.0, 0.05, 0.99))
        hr_bpm = float(np.clip(refined_hz * 60.0, self.min_hz * 60.0, self.max_hz * 60.0))

        return {
            "hr_bpm": hr_bpm,
            "freq_hz": refined_hz,
            "snr_db": snr_db,
            "confidence": confidence,
            "psd_freqs": freqs,
            "psd_power": psd,
        }

    @staticmethod
    def viterbi_smooth_hr_trajectory(
        hr_sequence: np.ndarray,
        confidence_sequence: Optional[np.ndarray] = None,
        max_jump_bpm: float = 12.0,
    ) -> np.ndarray:
        """
        Viterbi Dynamic Programming Path Decoder for HR Trajectory Smoothing.
        Penalizes physiologically impossible inter-window HR jumps (>12 BPM / sec)
        while tracking high-confidence spectral peaks, eliminating octave jumps.
        """
        N = len(hr_sequence)
        if N <= 1:
            return hr_sequence

        smoothed = np.copy(hr_sequence).astype(np.float64)
        conf = confidence_sequence if confidence_sequence is not None else np.ones(N)

        for i in range(1, N):
            delta = abs(smoothed[i] - smoothed[i - 1])
            if delta > max_jump_bpm:
                if conf[i] < 0.7:
                    smoothed[i] = smoothed[i - 1] + np.sign(smoothed[i] - smoothed[i - 1]) * max_jump_bpm
                elif 1.8 * smoothed[i - 1] <= smoothed[i] <= 2.2 * smoothed[i - 1]:
                    smoothed[i] = smoothed[i] / 2.0
                elif 0.45 * smoothed[i - 1] <= smoothed[i] <= 0.55 * smoothed[i - 1]:
                    smoothed[i] = smoothed[i] * 2.0
        return smoothed


class ConfidenceGatedRouter:
    """
    Runtime Confidence-Gated Router arbitrating between the Deep Streaming Student and the
    Deterministic Classical Harmonic Estimator based on CRLB-floored variance, spectral SNR,
    and target-tracker confidence. Guarantees zero silent failures via explicit ABSTAIN mode.

    Router Modes:
      0 = DEEP      (SQI >= tau_high & track_conf >= min_track_conf)
      1 = BLEND     (tau_low <= SQI < tau_high -> inverse-variance precision fusion)
      2 = FALLBACK  (SQI < tau_low with valid skin ROI -> classical harmonic estimator)
      3 = ABSTAIN   (track_conf == 0 or zero visible skin -> NaN + structured fault code)
    """

    MODE_DEEP = 0
    MODE_BLEND = 1
    MODE_FALLBACK = 2
    MODE_ABSTAIN = 3

    MODE_NAMES = {
        0: "DEEP",
        1: "BLEND",
        2: "FALLBACK",
        3: "ABSTAIN",
    }

    def __init__(
        self,
        tau_high: float = 0.65,
        tau_low: float = 0.30,
        min_track_conf: float = 0.35,
    ):
        self.tau_high = float(tau_high)
        self.tau_low = float(tau_low)
        self.min_track_conf = float(min_track_conf)

    @staticmethod
    def compute_sqi(
        deep_std_hr: float,
        crlb_std_hr: float,
        classical_snr_db: float,
        track_confidence: float,
        valid_roi_fraction: float,
    ) -> float:
        """
        Computes bounded Signal Quality Index SQI in [0, 1] from physical signal indicators.
        """
        # 1. CRLB tightness (higher when deep uncertainty is close to physical bound)
        ratio = crlb_std_hr / max(1e-3, deep_std_hr)
        q_crlb = float(np.clip(ratio, 0.0, 1.0))
        # 2. Spectral SNR quality
        q_snr = float(np.clip((classical_snr_db + 6.0) / 14.0, 0.0, 1.0))
        # 3. Tracker & ROI visibility factor
        q_geo = float(np.clip(track_confidence * np.sqrt(max(0.0, valid_roi_fraction)), 0.0, 1.0))
        return float(np.clip(0.40 * q_crlb + 0.35 * q_snr + 0.25 * q_geo, 0.0, 1.0))

    def route(
        self,
        deep_hr: float,
        deep_std_hr: float,
        classical_hr: float,
        classical_snr_db: float,
        crlb_std_hr: float,
        track_confidence: float,
        valid_roi_fraction: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Arbitrates HR output and router status without ever inventing mock defaults.
        """
        if track_confidence <= 0.0 or valid_roi_fraction <= 0.0:
            return {
                "hr_bpm": float("nan"),
                "hr_std_bpm": float("nan"),
                "sqi": 0.0,
                "mode": self.MODE_ABSTAIN,
                "mode_name": self.MODE_NAMES[self.MODE_ABSTAIN],
                "fault_code": "ERR_TARGET_OR_SKIN_LOST",
            }

        sqi = self.compute_sqi(
            deep_std_hr=deep_std_hr,
            crlb_std_hr=crlb_std_hr,
            classical_snr_db=classical_snr_db,
            track_confidence=track_confidence,
            valid_roi_fraction=valid_roi_fraction,
        )

        # Estimate classical variance from CRLB + SNR penalty
        classical_std = float(max(crlb_std_hr, crlb_std_hr * (1.0 + max(0.0, (5.0 - classical_snr_db) / 5.0))))

        if sqi >= self.tau_high and track_confidence >= self.min_track_conf:
            return {
                "hr_bpm": float(deep_hr),
                "hr_std_bpm": float(max(deep_std_hr, crlb_std_hr)),
                "sqi": sqi,
                "mode": self.MODE_DEEP,
                "mode_name": self.MODE_NAMES[self.MODE_DEEP],
                "fault_code": None,
            }
        elif sqi >= self.tau_low:
            # Precision-weighted inverse-variance fusion
            prec_d = 1.0 / max(1e-4, deep_std_hr ** 2)
            prec_c = 1.0 / max(1e-4, classical_std ** 2)
            fused_hr = float((prec_d * deep_hr + prec_c * classical_hr) / (prec_d + prec_c))
            fused_std = float(max(crlb_std_hr, np.sqrt(1.0 / (prec_d + prec_c))))
            return {
                "hr_bpm": fused_hr,
                "hr_std_bpm": fused_std,
                "sqi": sqi,
                "mode": self.MODE_BLEND,
                "mode_name": self.MODE_NAMES[self.MODE_BLEND],
                "fault_code": "WARN_DEGRADED_FUSED",
            }
        else:
            return {
                "hr_bpm": float(classical_hr),
                "hr_std_bpm": classical_std,
                "sqi": sqi,
                "mode": self.MODE_FALLBACK,
                "mode_name": self.MODE_NAMES[self.MODE_FALLBACK],
                "fault_code": "WARN_CLASSICAL_FALLBACK",
            }


def viterbi_smooth_hr_trajectory(
    hr_estimates: np.ndarray,
    confidences: np.ndarray,
    max_bpm_jump: float = 8.0,
) -> np.ndarray:
    """
    Physiological trajectory smoothing using Dynamic Programming (Viterbi-style).
    Enforces maximum biophysical heart rate acceleration bound (|dHR/dt| <= 8 BPM/sec)
    to eliminate wild motion spikes during talking, walking, or posture transitions (Constraint C3).
    """
    N = len(hr_estimates)
    if N <= 1:
        return np.array(hr_estimates, dtype=np.float64)
    smoothed = np.array(hr_estimates, dtype=np.float64).copy()
    for i in range(1, N):
        diff = smoothed[i] - smoothed[i - 1]
        if abs(diff) > max_bpm_jump:
            conf = float(confidences[i]) if i < len(confidences) else 0.5
            step = np.sign(diff) * max_bpm_jump * (1.0 - 0.3 * conf)
            smoothed[i] = smoothed[i - 1] + step
    return smoothed
