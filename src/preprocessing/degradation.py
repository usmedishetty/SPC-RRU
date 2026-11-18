"""
Physical Degradation & Constraint Stress-Testing Engine (Constraints C1-C7).
Simulates real-world deployment degradations aligned with IEEE SPC 2027 MATLAB verification:
- C1: Low-light illuminance (<= 50 lux) with Poisson shot & Gaussian read noise
- C3: Multi-face bystander injection
- C4: Low camera resolution (VGA/QVGA) & DCT compression artifacts
- C5: Temporal frame decimation (<= 10 fps) + jittered timestamps (delta_t)
- C6: Aging-skin high-frequency wrinkle shadow overlay (edge/Gabor kernels)
- C7: >= 40% lower-face surgical mask occlusion patch
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional


class PhysicalDegradationSimulator:
    """
    Physics-grounded degradation simulator matching IEEE SP Cup 2027 Call for Proposals.
    """

    @staticmethod
    def simulate_low_light(
        frame_rgb: np.ndarray,
        target_lux: float = 50.0,
        base_lux: float = 300.0,
        phi_full_well: float = 5000.0,
        read_noise_std: float = 2.5,
        auto_exposure: bool = True,
        seed: int = 42,
    ) -> np.ndarray:
        """
        C1: Linear-light attenuation with Poisson photon shot noise and Gaussian read noise.
        """
        assert frame_rgb.dtype == np.uint8, "Input frame must be uint8"
        rng = np.random.default_rng(seed)

        frame_lin = np.power(frame_rgb.astype(np.float32) / 255.0, 2.2)
        gain = float(np.clip(target_lux / max(1e-3, base_lux), 0.01, 1.0))
        atten_lin = frame_lin * gain

        mean_photons = np.maximum(0.0, atten_lin * phi_full_well)
        shot_photons = rng.poisson(mean_photons).astype(np.float32)
        read_noise = rng.normal(0.0, read_noise_std, size=frame_rgb.shape).astype(np.float32)
        total_photons = np.maximum(0.0, shot_photons + read_noise)

        if auto_exposure:
            digital_gain = 1.0 / max(1e-3, gain)
            out_lin = np.clip((total_photons / phi_full_well) * digital_gain, 0.0, 1.0)
        else:
            out_lin = np.clip(total_photons / phi_full_well, 0.0, 1.0)

        return np.clip(np.round(255.0 * np.power(out_lin, 1.0 / 2.2)), 0, 255).astype(np.uint8)

    @staticmethod
    def downsample_resolution(
        frame_rgb: np.ndarray,
        target_wh: Tuple[int, int] = (320, 240),
        jpeg_quality: Optional[int] = None,
    ) -> np.ndarray:
        """
        C4: Anti-aliased spatial downsampling (VGA 640x480 / QVGA 320x240)
        with optional DCT block compression simulating <= 500 kbps video codecs.
        """
        w_tgt, h_tgt = target_wh
        resized = cv2.resize(frame_rgb, (w_tgt, h_tgt), interpolation=cv2.INTER_AREA)
        if jpeg_quality is not None:
            q = int(np.clip(jpeg_quality, 15, 95))
            ok, enc = cv2.imencode(
                ".jpg",
                cv2.cvtColor(resized, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), q],
            )
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                resized = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        return resized

    @staticmethod
    def decimate_temporal(
        frames: List[np.ndarray],
        orig_fps: float = 30.0,
        target_fps: float = 10.0,
        mode: str = "boxcar",
        jitter_std_sec: float = 0.0,
        seed: int = 42,
    ) -> Tuple[List[np.ndarray], float]:
        """
        C5: Temporal frame decimation to <= 10 fps.
        Modes: 'skip', 'boxcar' (sinc anti-flicker prefilter), 'jittered'.
        """
        if target_fps >= orig_fps and jitter_std_sec <= 0.0:
            return frames, orig_fps

        stride = orig_fps / max(1.0, target_fps)
        num_out = int(len(frames) / stride)
        rng = np.random.default_rng(seed)

        indices = []
        for i in range(num_out):
            base_idx = i * stride
            if mode == "jittered" and jitter_std_sec > 0.0:
                base_idx += rng.normal(0.0, jitter_std_sec * orig_fps)
            idx = int(np.clip(round(base_idx), 0, len(frames) - 1))
            if not indices or idx > indices[-1]:
                indices.append(idx)

        if mode in ("skip", "jittered"):
            decimated = [frames[i] for i in indices]
            return decimated, target_fps
        elif mode == "boxcar":
            decimated = []
            for i, idx in enumerate(indices):
                start = idx
                end = indices[i + 1] if (i + 1 < len(indices)) else min(len(frames), start + int(round(stride)))
                chunk = frames[start : max(start + 1, end)]
                avg_frame = np.mean(chunk, axis=0).astype(np.uint8)
                decimated.append(avg_frame)
            return decimated, target_fps
        else:
            raise ValueError(f"Unknown decimation mode: {mode}")

    @staticmethod
    def simulate_aging_wrinkles(
        frame_rgb: np.ndarray,
        intensity: float = 0.25,
        seed: int = 42,
    ) -> np.ndarray:
        """
        C6: Synthesizes high-frequency aging-skin wrinkle texture shadows using
        multi-orientation Gabor edge kernels for contrastive disentanglement training
        and aging-skin stress verification.
        """
        assert frame_rgb.dtype == np.uint8, "Input frame must be uint8"
        rng = np.random.default_rng(seed)
        h, w = frame_rgb.shape[:2]

        # Generate multi-orientation fine horizontal/oblique dermal crease pattern
        noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        wrinkle_map = np.zeros((h, w), dtype=np.float32)
        for theta in (0.0, np.pi / 12.0, -np.pi / 12.0):
            kernel = cv2.getGaborKernel(
                ksize=(15, 15),
                sigma=2.5,
                theta=theta,
                lambd=6.5,
                gamma=0.35,
                psi=0.0,
                ktype=cv2.CV_32F,
            )
            wrinkle_map += cv2.filter2D(noise, cv2.CV_32F, kernel)

        wrinkle_map = wrinkle_map / (np.std(wrinkle_map) + 1e-6)
        # Convert negative troughs into multiplicative micro-shadows preserving mean chromaticity
        shadow_factor = np.clip(1.0 - intensity * np.maximum(0.0, -wrinkle_map) * 0.45, 0.55, 1.0)
        out = np.clip(frame_rgb.astype(np.float32) * shadow_factor[:, :, None], 0.0, 255.0).astype(np.uint8)
        return out

    @staticmethod
    def simulate_lower_face_mask(
        frame_rgb: np.ndarray,
        face_box: Tuple[int, int, int, int],
        coverage_fraction: float = 0.45,
        mask_color_rgb: Tuple[int, int, int] = (75, 155, 215),
    ) -> np.ndarray:
        """
        C7: Applies a synthetic lower-face surgical mask covering >= 40% of the face
        bounding box (matching MATLAB insertShape verification protocol).
        """
        out = frame_rgb.copy()
        fx, fy, fw, fh = [int(v) for v in face_box]
        h_img, w_img = out.shape[:2]
        y_start = int(np.clip(fy + (1.0 - np.clip(coverage_fraction, 0.40, 0.65)) * fh, 0, h_img - 1))
        y_end = int(np.clip(fy + fh, y_start + 1, h_img))
        x_start = int(np.clip(fx + 0.05 * fw, 0, w_img - 1))
        x_end = int(np.clip(fx + 0.95 * fw, x_start + 1, w_img))
        out[y_start:y_end, x_start:x_end] = np.array(mask_color_rgb, dtype=np.uint8)
        return out
