"""
Active Individual Typology Angle (ITA) & Dermatological Conditioning Module.
Quantifies epidermal pigmentation in CIE 1976 L*a*b* color space (Constraint C2)
and emits:
  1. Continuous 10-D conditioning vector e_ITA for FiLM network modulation & Fairness Loss.
  2. Spatial ITA heterogeneity (sigma_ITA) and per-micro-patch homogeneity weights
     to handle vitiligo and localized dermatological pigment variations.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Any, List


class ITASkinClassifier:
    """
    Computes Individual Typology Angle (ITA), Fitzpatrick stratum mapping (TypeI-TypeVI),
    vitiligo heterogeneity index, and neural conditioning vector e_ITA.
    """

    STRATUM_MAP = [
        (55.0, "ITA-1", "TypeI", 0),
        (41.0, "ITA-2", "TypeII", 1),
        (28.0, "ITA-3", "TypeIII", 2),
        (10.0, "ITA-4", "TypeIV", 3),
        (-30.0, "ITA-5", "TypeV", 4),
    ]

    @classmethod
    def ita_to_stratum(cls, ita_deg: float) -> Tuple[str, str, int]:
        """Maps continuous ITA angle (degrees) to (ITA tag, Fitzpatrick type, 0-5 index)."""
        for thresh, ita_tag, fitz_tag, idx in cls.STRATUM_MAP:
            if ita_deg > thresh:
                return ita_tag, fitz_tag, idx
        return "ITA-6", "TypeVI", 5

    @staticmethod
    def _rgb_to_lab_float(roi_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        L = lab[:, :, 0] * (100.0 / 255.0)
        a = lab[:, :, 1] - 128.0
        b = lab[:, :, 2] - 128.0
        return L, a, b

    @classmethod
    def compute_ita(cls, roi_rgb: np.ndarray) -> Tuple[float, str, Dict[str, float]]:
        """
        Calculates median ITA angle (degrees), stratum tag, and CIE L*a*b* summary.
        Preserves backward compatibility with legacy callers.
        """
        if roi_rgb.size == 0:
            return 0.0, "ITA-Undefined", {"L": 0.0, "a": 0.0, "b": 0.0, "sigma_ita": 0.0}

        L, a, b = cls._rgb_to_lab_float(roi_rgb)

        # Exclude extreme specular glare (L > 95) and cast shadows (L < 12)
        valid = (L >= 12.0) & (L <= 95.0)
        if np.sum(valid) < 16:
            valid = np.ones_like(L, dtype=bool)

        L_v = L[valid]
        a_v = a[valid]
        b_v = b[valid]

        med_L = float(np.median(L_v))
        med_a = float(np.median(a_v))
        med_b = float(np.median(b_v))

        # Guard arctan pole under cool daylight white-balance where fair skin (L*>50) has slight negative b*
        if med_L > 50.0 and med_b < 0.5:
            denom = max(abs(med_b), 0.5)
        else:
            denom = med_b if abs(med_b) > 1e-4 else (1e-4 if med_b >= 0 else -1e-4)
        ita_deg = float(np.arctan((med_L - 50.0) / denom) * (180.0 / np.pi))

        # Pixel-wise ITA dispersion for vitiligo / pigment heterogeneity sensing
        b_safe = np.where(np.abs(b_v) > 1e-2, b_v, np.where(b_v >= 0, 1e-2, -1e-2))
        ita_px = np.arctan((L_v - 50.0) / b_safe) * (180.0 / np.pi)
        # Robust IQR-based std estimate suppresses outlier noise
        q75, q25 = np.percentile(ita_px, [75, 25])
        sigma_ita = float((q75 - q25) / 1.349)

        ita_tag, _, _ = cls.ita_to_stratum(ita_deg)
        return ita_deg, ita_tag, {
            "L": med_L,
            "a": med_a,
            "b": med_b,
            "sigma_ita": sigma_ita,
        }

    @classmethod
    def compute_conditioning(
        cls,
        roi_rgb: np.ndarray,
        grid_size: int = 4,
        gradient_decay: float = 0.04,
    ) -> Dict[str, Any]:
        """
        Computes active neural conditioning vector e_ITA [10] and dermatological
        micro-patch homogeneity weights (C2 vitiligo + Fitzpatrick I-VI fairness).

        Vector e_ITA layout (10-D float32):
          [ita_norm, sin(ita), cos(ita), sigma_ita_norm, one_hot_stratum_0..5]
        """
        ita_deg, ita_tag, stats = cls.compute_ita(roi_rgb)
        _, fitzpatrick, stratum_idx = cls.ita_to_stratum(ita_deg)
        sigma_ita = stats["sigma_ita"]

        ita_rad = np.deg2rad(ita_deg)
        one_hot = np.zeros(6, dtype=np.float32)
        one_hot[stratum_idx] = 1.0

        e_ita = np.concatenate([
            np.array([
                np.clip(ita_deg / 90.0, -1.0, 1.0),
                np.sin(ita_rad),
                np.cos(ita_rad),
                np.clip(sigma_ita / 45.0, 0.0, 1.0),
            ], dtype=np.float32),
            one_hot,
        ])

        # Compute micro-patch homogeneity weights for vitiligo boundary rejection
        patch_weights: List[float] = []
        vitiligo_flag = False
        if roi_rgb.size > 0 and roi_rgb.shape[0] >= grid_size and roi_rgb.shape[1] >= grid_size:
            L, _, b = cls._rgb_to_lab_float(roi_rgb)
            b_safe = np.where(np.abs(b) > 1e-2, b, np.where(b >= 0, 1e-2, -1e-2)).astype(np.float32)
            ita_map = (np.arctan((L - 50.0) / b_safe) * (180.0 / np.pi)).astype(np.float32)
            gx = cv2.Sobel(ita_map, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(ita_map, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = np.sqrt(gx * gx + gy * gy)

            h, w = ita_map.shape
            hs = max(1, h // grid_size)
            ws = max(1, w // grid_size)
            patch_medians = []
            for r in range(grid_size):
                for c in range(grid_size):
                    sub_grad = grad_mag[r * hs : (r + 1) * hs, c * ws : (c + 1) * ws]
                    sub_ita = ita_map[r * hs : (r + 1) * hs, c * ws : (c + 1) * ws]
                    if sub_grad.size == 0:
                        patch_weights.append(0.0)
                        continue
                    mean_g = float(np.mean(sub_grad))
                    patch_weights.append(float(np.exp(-gradient_decay * mean_g)))
                    patch_medians.append(float(np.median(sub_ita)))

            # Bimodal pigment dispersion across sub-patches flags vitiligo/patchy dermatology
            if len(patch_medians) >= 4 and (np.max(patch_medians) - np.min(patch_medians)) > 28.0:
                vitiligo_flag = True
        else:
            patch_weights = [1.0] * (grid_size * grid_size)

        w_arr = np.asarray(patch_weights, dtype=np.float32)
        w_sum = float(np.sum(w_arr))
        if w_sum > 1e-6:
            w_arr = w_arr / w_sum

        return {
            "ita_deg": ita_deg,
            "ita_stratum": ita_tag,
            "fitzpatrick_type": "Vitiligo" if vitiligo_flag else fitzpatrick,
            "stratum_index": stratum_idx,
            "sigma_ita": sigma_ita,
            "vitiligo_detected": vitiligo_flag,
            "e_ita": e_ita,
            "patch_weights": w_arr,
            "lab_stats": stats,
        }
