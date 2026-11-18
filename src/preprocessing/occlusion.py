"""
Dynamic Spatial Attention Mask & Occlusion Engine (Constraint C7 >= 40% Lower-Face Mask).
Eliminates all hardcoded YCrCb/RGB skin-color hyper-rectangles (Zero-Hardcoding Contract / C2).
Detects occlusion by measuring subject-relative CIE L*a*b* chromatic divergence (Delta-E)
and texture/hue discontinuity between upper-face reference skin (forehead/glabella) and
candidate lower-face ROIs, explicitly hard-zeroing occluded patches and reweighting attention
onto forehead and periocular vascular beds.
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Any, Optional


class MaskOcclusionDetector:
    """
    Skin-tone-invariant occlusion detector using subject-relative CIE Lab chromatic
    distance (Delta-E) instead of hardcoded RGB/YCrCb skin-color boxes.
    Supports both 6-zone anatomical dictionaries and legacy 3-zone (forehead, cheeks) calls.
    """

    @staticmethod
    def _lab_distribution(crop_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns robust (median_Lab, mad_Lab) for a uint8 RGB crop."""
        lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        L = lab[:, :, 0] * (100.0 / 255.0)
        a = lab[:, :, 1] - 128.0
        b = lab[:, :, 2] - 128.0
        stacked = np.stack([L, a, b], axis=-1).reshape(-1, 3)
        med = np.median(stacked, axis=0)
        mad = np.median(np.abs(stacked - med), axis=0) * 1.4826 + 2.0
        return med, mad

    @classmethod
    def _chromatic_visibility(
        cls,
        ref_med: np.ndarray,
        ref_mad: np.ndarray,
        target_crop: np.ndarray,
    ) -> float:
        """
        Computes continuous skin visibility probability v_m in [0, 1] relative to the
        subject's own upper-face reference Lab distribution. Works identically across
        Fitzpatrick I-VI because reference skin is self-calibrated per subject.
        """
        if target_crop.size == 0:
            return 0.0
        tgt_med, _ = cls._lab_distribution(target_crop)
        # Weight chromaticity (a*, b*) higher than luminance (L*) to ignore natural facial shading
        diff = tgt_med - ref_med
        delta_chroma = float(np.sqrt((diff[1] ** 2) + (diff[2] ** 2)))
        delta_lum = float(abs(diff[0]))
        # Standardized chromatic divergence scaled by reference dispersion
        chroma_scale = float(np.sqrt(ref_mad[1] ** 2 + ref_mad[2] ** 2))
        norm_chroma_dist = delta_chroma / max(6.0, chroma_scale)
        # Combine absolute Delta-E chroma shift and relative divergence
        # Surgical masks (blue/white/black/green) produce delta_chroma > 14 or delta_lum > 35
        occlusion_score = max(
            (delta_chroma - 8.0) / 14.0,
            (norm_chroma_dist - 1.8) / 2.2,
            (delta_lum - 30.0) / 30.0,
        )
        visibility = float(np.clip(1.0 - occlusion_score, 0.0, 1.0))
        return visibility

    @classmethod
    def compute_dynamic_attention(
        cls,
        rois: Dict[str, np.ndarray],
        quality_scores: Optional[Dict[str, float]] = None,
        visibility_threshold: float = 0.55,
        temperature: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Computes per-ROI visibility probabilities, C7 lower-face occlusion flag (>= 40%),
        explicit binary hard-zero mask, and temperature-scaled masked softmax attention weights.
        """
        # Establish subject-self reference from forehead / glabella upper-face tissue
        ref_key = "forehead" if ("forehead" in rois and rois["forehead"].size > 0) else None
        if ref_key is None:
            for candidate in ("glabella", "left_forehead", "right_forehead"):
                if candidate in rois and rois[candidate].size > 0:
                    ref_key = candidate
                    break

        if ref_key is None:
            zero_map = {k: 0.0 for k in rois}
            return {
                "is_masked": False,
                "occlusion_ratio": 1.0,
                "mask_confidence": 0.0,
                "visibility": zero_map,
                "hard_mask": {k: False for k in rois},
                "attention_weights": zero_map,
            }

        ref_med, ref_mad = cls._lab_distribution(rois[ref_key])

        visibility: Dict[str, float] = {}
        for name, crop in rois.items():
            if name == ref_key:
                visibility[name] = 1.0
            else:
                visibility[name] = cls._chromatic_visibility(ref_med, ref_mad, crop)

        # Evaluate lower-face occlusion fraction (C7 trigger >= 0.40)
        lower_keys = [k for k in rois if "cheek" in k or "mouth" in k or "chin" in k]
        if len(lower_keys) > 0:
            lower_occ = float(np.mean([1.0 - visibility[k] for k in lower_keys]))
        else:
            lower_occ = 0.0

        is_masked = lower_occ >= 0.40
        mask_confidence = float(np.clip(lower_occ, 0.0, 1.0))

        # Hard-zero mask: if C7 triggered, explicitly zero all lower-face patches
        hard_mask: Dict[str, bool] = {}
        for name in rois:
            if is_masked and name in lower_keys:
                hard_mask[name] = False
            else:
                hard_mask[name] = visibility[name] >= visibility_threshold

        # Ensure at least reference upper-face zone remains active if valid pixels exist
        if not any(hard_mask.values()):
            hard_mask[ref_key] = True

        # Dynamic masked softmax reweighting combining visibility & optional ROI quality scores
        logits = {}
        for name in rois:
            if not hard_mask[name]:
                logits[name] = -np.inf
                continue
            q = float(quality_scores.get(name, 1.0)) if quality_scores else 1.0
            # Slight anatomical prior favoring supraorbital/forehead & periocular capillary beds
            anat_prior = 0.35 if ("forehead" in name or "glabella" in name) else (
                0.20 if "periocular" in name else 0.0
            )
            logits[name] = (visibility[name] * q + anat_prior) / max(0.1, temperature)

        valid_logits = [v for v in logits.values() if np.isfinite(v)]
        max_l = max(valid_logits) if valid_logits else 0.0
        exp_vals = {
            k: (float(np.exp(v - max_l)) if np.isfinite(v) else 0.0)
            for k, v in logits.items()
        }
        total_exp = sum(exp_vals.values()) + 1e-8
        attention_weights = {k: float(v / total_exp) for k, v in exp_vals.items()}

        return {
            "is_masked": is_masked,
            "occlusion_ratio": lower_occ,
            "mask_confidence": mask_confidence,
            "visibility": visibility,
            "hard_mask": hard_mask,
            "attention_weights": attention_weights,
        }

    @classmethod
    def detect_occlusion(
        cls,
        forehead_crop: np.ndarray,
        left_cheek_crop: np.ndarray,
        right_cheek_crop: np.ndarray,
    ) -> Tuple[bool, float, Dict[str, float]]:
        """
        Backward-compatible 3-zone occlusion interface using subject-relative Lab matching
        (zero hardcoded skin-color bounds).
        """
        if forehead_crop.size == 0 or left_cheek_crop.size == 0 or right_cheek_crop.size == 0:
            return False, 0.0, {"forehead": 0.50, "left_cheek": 0.25, "right_cheek": 0.25}

        res = cls.compute_dynamic_attention({
            "forehead": forehead_crop,
            "left_cheek": left_cheek_crop,
            "right_cheek": right_cheek_crop,
        })

        if res["is_masked"]:
            weights = {"forehead": 1.0, "left_cheek": 0.0, "right_cheek": 0.0}
        else:
            # Smoothly blend toward balanced anatomical weights when unmasked
            att = res["attention_weights"]
            weights = {
                "forehead": float(att["forehead"]),
                "left_cheek": float(att["left_cheek"]),
                "right_cheek": float(att["right_cheek"]),
            }
        return res["is_masked"], res["mask_confidence"], weights
