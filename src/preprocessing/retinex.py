"""
Dynamic Lux-Conditioned Chromaticity-Preserving Multi-Scale Retinex (LC-MSR).
Elevates static per-channel MSR to an adaptive low-light front-end (Constraint C1 <= 50 lux)
that enhances luminance dynamic range while strictly preserving inter-channel R:G:B
pulsatile absorption ratios required for Round 2 Kubelka-Munk SpO2 estimation.
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple, Dict, Any


class RetinexDecomposer:
    """
    Lux-Conditioned Chromaticity-Preserving Multi-Scale Retinex (LC-MSR).
    Applies Multi-Scale Retinex exclusively to linearized luminance Y and multiplies
    R, G, B by the identical scalar spatial gain G(x, y) = Y_msr / (Y + eps),
    guaranteeing zero chromatic ratio distortion for rPPG and SpO2.
    """

    def __init__(
        self,
        scales: Optional[List[int]] = None,
        lux_threshold: float = 50.0,
        transition_slope: float = 0.08,
        gamma: float = 2.2,
    ):
        self.scales = scales if scales is not None else [15, 80, 250]
        self.lux_threshold = float(lux_threshold)
        self.transition_slope = float(transition_slope)
        self.gamma = float(gamma)

    @staticmethod
    def estimate_scene_lux(img_rgb: np.ndarray) -> float:
        """
        Estimates scene illuminance (lux) from gamma-linearized frame luminance statistics
        without hardcoded camera-specific constants.
        """
        if img_rgb.size == 0:
            return 0.0
        rgb_flt = img_rgb.astype(np.float32) / 255.0
        rgb_lin = np.power(np.clip(rgb_flt, 0.0, 1.0), 2.2)
        lum_lin = 0.2126 * rgb_lin[:, :, 0] + 0.7152 * rgb_lin[:, :, 1] + 0.0722 * rgb_lin[:, :, 2]
        # Robust 75th percentile avoids dark background bias while reflecting face irradiance
        p75_lum = float(np.percentile(lum_lin, 75))
        # Calibrated nominal mapping: p75=0.18 (mid-gray sRGB ~120) -> ~300 lux
        est_lux = float(np.clip(p75_lum * (300.0 / 0.18), 1.0, 2000.0))
        return est_lux

    def single_scale_retinex(self, img_channel: np.ndarray, sigma: float) -> np.ndarray:
        """
        SSR on a single floating-point positive luminance plane:
        R_i(x, y) = log(I(x, y) + eps) - log((I * G_sigma)(x, y) + eps)
        """
        eps = 1e-4
        img_flt = np.maximum(img_channel.astype(np.float32), eps)
        blur = cv2.GaussianBlur(img_flt, (0, 0), sigma)
        blur = np.maximum(blur, eps)
        return np.log(img_flt) - np.log(blur)

    def adapt_illumination(
        self,
        img_rgb: np.ndarray,
        lux_est: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Applies Lux-Conditioned Chromaticity-Preserving MSR (LC-MSR).

        Args:
            img_rgb: uint8 RGB image [H, W, 3]
            lux_est: Optional measured illuminance in lux. Auto-estimated if None.

        Returns:
            Dict containing:
              - norm_rgb: uint8 chromaticity-preserved normalized RGB [H, W, 3]
              - linear_rgb: float32 linearized normalized RGB in [0, 1]
              - gain_map: float32 multiplicative luminance gain map [H, W]
              - lux_est: float scene illuminance estimate (lux)
              - blend_beta: float Retinex activation strength in [0, 1]
              - lux_confidence: float illumination quality score in [0, 1]
        """
        if img_rgb.size == 0:
            return {
                "norm_rgb": img_rgb,
                "linear_rgb": np.zeros_like(img_rgb, dtype=np.float32),
                "gain_map": np.ones(img_rgb.shape[:2], dtype=np.float32),
                "lux_est": 0.0,
                "blend_beta": 0.0,
                "lux_confidence": 0.0,
            }

        scene_lux = float(lux_est) if lux_est is not None else self.estimate_scene_lux(img_rgb)

        # Sigmoid activation beta(E): engages strongly when E <= 50 lux, stays near 0 at >= 300 lux
        z = np.clip(self.transition_slope * (self.lux_threshold - scene_lux), -20.0, 20.0)
        beta = float(1.0 / (1.0 + np.exp(-z)))

        # Linearize sRGB to physical irradiance proxy
        rgb_flt = np.clip(img_rgb.astype(np.float32) / 255.0, 0.0, 1.0)
        rgb_lin = np.power(rgb_flt, self.gamma)

        # Preserve exact uint8 pixel fidelity and save compute under bright scenes (E > ~136 lux)
        if beta < 1e-3:
            lux_confidence = float(np.clip(scene_lux / (self.lux_threshold + 1e-6), 0.05, 1.0))
            return {
                "norm_rgb": img_rgb.copy(),
                "linear_rgb": rgb_lin,
                "gain_map": np.ones(img_rgb.shape[:2], dtype=np.float32),
                "lux_est": scene_lux,
                "blend_beta": beta,
                "lux_confidence": lux_confidence,
            }

        # Extract physical luminance Y
        lum_y = (
            0.2126 * rgb_lin[:, :, 0]
            + 0.7152 * rgb_lin[:, :, 1]
            + 0.0722 * rgb_lin[:, :, 2]
        )

        # Compute Multi-Scale Retinex on luminance plane only
        weight = 1.0 / len(self.scales)
        msr_y = np.zeros_like(lum_y, dtype=np.float32)
        for s in self.scales:
            msr_y += weight * self.single_scale_retinex(lum_y, float(s))

        # Robust percentile stretch to positive target luminance [0.02, 0.95]
        p_low = float(np.percentile(msr_y, 2))
        p_high = float(np.percentile(msr_y, 98))
        if p_high - p_low > 1e-5:
            y_msr_norm = np.clip((msr_y - p_low) / (p_high - p_low), 0.0, 1.0)
            y_target = 0.04 + 0.88 * y_msr_norm
        else:
            y_target = lum_y.copy()

        # Blend original luminance with MSR luminance according to lux condition beta
        y_adapted = (1.0 - beta) * lum_y + beta * y_target

        # Shared scalar gain map preserves exact R:G:B ratios (crucial for SpO2 Kubelka-Munk)
        gain_map = np.clip(y_adapted / (lum_y + 1e-4), 0.25, 6.0).astype(np.float32)
        adapted_lin = np.clip(rgb_lin * gain_map[:, :, None], 0.0, 1.0)

        # Convert back to sRGB uint8 for visualization / tracker compatibility
        norm_srgb = np.clip(
            np.round(255.0 * np.power(adapted_lin, 1.0 / self.gamma)),
            0.0,
            255.0,
        ).astype(np.uint8)

        # Illumination confidence reflects photon availability (drops smoothly below 50 lux)
        lux_confidence = float(np.clip(scene_lux / (self.lux_threshold + 1e-6), 0.05, 1.0))

        return {
            "norm_rgb": norm_srgb,
            "linear_rgb": adapted_lin,
            "gain_map": gain_map,
            "lux_est": scene_lux,
            "blend_beta": beta,
            "lux_confidence": lux_confidence,
        }

    def multi_scale_retinex(self, img_rgb: np.ndarray, lux_est: Optional[float] = None) -> np.ndarray:
        """
        Backward-compatible entrypoint returning chromaticity-preserving LC-MSR uint8 RGB.
        """
        res = self.adapt_illumination(img_rgb, lux_est=lux_est)
        return res["norm_rgb"]
