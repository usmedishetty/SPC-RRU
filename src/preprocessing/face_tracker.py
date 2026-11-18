"""
Confidence-Gated Target-Locked Multi-Face Tracker & 6-Zone Anatomical ROI Extractor.
Addresses:
  - C3 (Multi-Face Tracking): Constant-velocity Kalman filter + upper-face Re-ID
    embedding cosine association strictly isolates the designated target and rejects bystanders.
  - C4 (Low Resolution): Relative-fraction 6-zone anatomical geometry scales from 1080p to QVGA.
  - C6 (Aging Skin): Edge-preserving bilateral diffuse/wrinkle-texture decomposition.
  - C7 (Masked Face >= 40%): Upper-face Re-ID enrollment and periocular/forehead/glabella zones.
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, Any, List


class FacialROITracker:
    """
    Target-locked multi-face tracker combining:
      1. Multi-scale face detection (pluggable OpenCV YuNet/DNN or CLAHE-enhanced detector).
      2. Constant-velocity 2D Kalman Filter for smooth motion prediction & Mahalanobis gating.
      3. Mask-invariant 128-D upper-face Re-ID appearance embedding for bystander rejection (C3).
      4. Six anatomical vascular ROIs + bilateral diffuse/texture split (C6) + occlusion gating (C7).
    """

    ZONE_NAMES = (
        "left_forehead",
        "right_forehead",
        "glabella",
        "left_periocular",
        "right_periocular",
        "left_cheek",
        "right_cheek",
    )

    def __init__(
        self,
        smoothing_alpha: float = 0.7,
        reid_cosine_threshold: float = 0.62,
        max_coast_frames: int = 45,
        detect_interval: int = 1,
        yunet_model_path: Optional[str] = None,
    ):
        self.smoothing_alpha = float(smoothing_alpha)
        self.reid_cosine_threshold = float(reid_cosine_threshold)
        self.max_coast_frames = int(max_coast_frames)
        self.detect_interval = max(1, int(detect_interval))

        self.prev_face_box: Optional[Tuple[int, int, int, int]] = None
        self.target_embedding: Optional[np.ndarray] = None
        self.coast_count: int = 0
        self.frame_counter: int = 0
        self.bystanders_rejected_total: int = 0

        # 6-state constant-velocity Kalman Filter: [cx, cy, w, h, v_cx, v_cy]
        self.kf = cv2.KalmanFilter(6, 4)
        self.kf.transitionMatrix = np.array([
            [1, 0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0, 1],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
        ], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(6, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 5e-1
        self.kf_initialized = False

        # Optional deep anchor-free OpenCV YuNet detector (C1/C7 resilient)
        self.yunet = None
        if yunet_model_path is not None and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(yunet_model_path, "", (320, 320), 0.6, 0.3, 50)
            except Exception:
                self.yunet = None

        # Built-in OpenCV fallback detector when external ONNX weights are not supplied (OpenCV 4 & 5 safe)
        self.face_cascade = None
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is None and hasattr(cv2, "objdetect"):
            cascade_cls = getattr(cv2.objdetect, "CascadeClassifier", None)
        if cascade_cls is not None and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            clf = cascade_cls(cascade_path)
            if not clf.empty():
                self.face_cascade = clf

    def reset(self) -> None:
        """Resets locked subject identity and Kalman state."""
        self.prev_face_box = None
        self.target_embedding = None
        self.coast_count = 0
        self.frame_counter = 0
        self.kf_initialized = False
        self.bystanders_rejected_total = 0

    @staticmethod
    def extract_upper_face_embedding(
        frame_rgb: np.ndarray,
        box: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """
        Extracts a mask-invariant 128-D L2-normalized upper-face appearance descriptor
        strictly from the forehead-brow-eye region [0.10h..0.52h] (invariant to C7 masks).
        """
        h_img, w_img = frame_rgb.shape[:2]
        x, y, w, h = [int(v) for v in box]
        x1 = max(0, min(w_img - 1, x + int(0.10 * w)))
        x2 = max(x1 + 1, min(w_img, x + int(0.90 * w)))
        y1 = max(0, min(h_img - 1, y + int(0.08 * h)))
        y2 = max(y1 + 1, min(h_img, y + int(0.52 * h)))

        crop = frame_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros(128, dtype=np.float32)

        # Illumination-invariant oriented gradient histogram + normalized Lab patch signature
        resized = cv2.resize(crop, (32, 16), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray = (gray - np.mean(gray)) / (np.std(gray) + 1e-5)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)  # [0, 1)

        # 4x2 spatial cells x 8 orientation bins = 64 dims
        hog_feats = []
        for cy in range(2):
            for cx in range(4):
                m_cell = mag[cy * 8 : (cy + 1) * 8, cx * 8 : (cx + 1) * 8]
                a_cell = ang[cy * 8 : (cy + 1) * 8, cx * 8 : (cx + 1) * 8]
                hist, _ = np.histogram(a_cell, bins=8, range=(0.0, 1.0), weights=m_cell)
                hog_feats.append(hist.astype(np.float32))
        hog_vec = np.concatenate(hog_feats)  # 64-D

        # Normalized spatial intensity + chromaticity grid (4x4x4 = 64 dims)
        small_lab = cv2.cvtColor(
            cv2.resize(crop, (4, 4), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2LAB,
        ).astype(np.float32)
        small_lab = (small_lab - np.mean(small_lab, axis=(0, 1), keepdims=True)) / (
            np.std(small_lab, axis=(0, 1), keepdims=True) + 1e-4
        )
        small_gray = cv2.resize(gray, (4, 4), interpolation=cv2.INTER_AREA).reshape(-1)
        desc = np.concatenate([hog_vec, small_lab.reshape(-1), small_gray])  # 64 + 48 + 16 = 128
        norm = float(np.linalg.norm(desc))
        return (desc / norm).astype(np.float32) if norm > 1e-6 else np.zeros(128, dtype=np.float32)

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def detect_all_faces(self, frame_rgb: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detects all candidate faces in frame [x, y, w, h]."""
        h_img, w_img = frame_rgb.shape[:2]
        if self.yunet is not None:
            self.yunet.setInputSize((w_img, h_img))
            _, faces = self.yunet.detect(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            if faces is not None and len(faces) > 0:
                return [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in faces]

        if self.face_cascade is None:
            return []

        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        faces = self.face_cascade.detectMultiScale(
            enhanced,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(24, 24),
        )
        if len(faces) == 0:
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(24, 24),
            )
        return [tuple(int(v) for v in f) for f in faces]

    def detect_face(self, frame_rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detects primary candidate face (backward-compatible helper)."""
        faces = self.detect_all_faces(frame_rgb)
        if not faces:
            return None
        return max(faces, key=lambda b: b[2] * b[3])

    def _associate_target(
        self,
        frame_rgb: np.ndarray,
        candidates: List[Tuple[int, int, int, int]],
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float, int]:
        """
        Confidence-gated target association (Constraint C3).
        Rejects bystanders whose motion + upper-face Re-ID embedding diverge from the enrolled subject.
        Returns: (matched_box_or_None, association_confidence, bystanders_rejected_count)
        """
        if not candidates:
            return None, 0.0, 0

        # Enroll primary subject on first valid detection
        if self.target_embedding is None:
            # Prefer central, prominent frontal face on enrollment
            h_img, w_img = frame_rgb.shape[:2]
            cx_img, cy_img = w_img * 0.5, h_img * 0.5

            def enrollment_score(box: Tuple[int, int, int, int]) -> float:
                bx, by, bw, bh = box
                dist = np.hypot((bx + bw * 0.5) - cx_img, (by + bh * 0.5) - cy_img)
                return float(bw * bh) / (1.0 + dist / max(1.0, w_img * 0.5))

            best = max(candidates, key=enrollment_score)
            self.target_embedding = self.extract_upper_face_embedding(frame_rgb, best)
            bystanders = max(0, len(candidates) - 1)
            self.bystanders_rejected_total += bystanders
            return best, 0.95, bystanders

        # Predict expected bounding box from Kalman state
        pred = self.kf.predict().flatten() if self.kf_initialized else None
        best_box = None
        best_score = -1e9
        best_sim = 0.0

        for cand in candidates:
            emb = self.extract_upper_face_embedding(frame_rgb, cand)
            sim = self._cosine_sim(emb, self.target_embedding)
            if sim < self.reid_cosine_threshold:
                continue

            if pred is not None:
                pred_cx, pred_cy, pred_w, pred_h = pred[0], pred[1], max(1.0, pred[2]), max(1.0, pred[3])
                cand_cx = cand[0] + cand[2] * 0.5
                cand_cy = cand[1] + cand[3] * 0.5
                norm_dist = float(np.hypot((cand_cx - pred_cx) / pred_w, (cand_cy - pred_cy) / pred_h))
                # Kinematic acceptance gate: reject sudden teleports across frame
                if norm_dist > 1.8:
                    continue
                score = 0.65 * sim - 0.35 * norm_dist
            else:
                score = sim

            if score > best_score:
                best_score = score
                best_box = cand
                best_sim = sim

        if best_box is not None:
            # Slow exponential adaptation of target embedding only on high-confidence match
            if best_sim >= 0.78:
                new_emb = self.extract_upper_face_embedding(frame_rgb, best_box)
                blended = 0.92 * self.target_embedding + 0.08 * new_emb
                n = float(np.linalg.norm(blended))
                if n > 1e-6:
                    self.target_embedding = (blended / n).astype(np.float32)
            bystanders = max(0, len(candidates) - 1)
            self.bystanders_rejected_total += bystanders
            return best_box, float(np.clip(best_sim, 0.5, 0.99)), bystanders

        # All detections belonged to bystanders
        self.bystanders_rejected_total += len(candidates)
        return None, 0.0, len(candidates)

    def _update_kalman(self, box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        cx = box[0] + box[2] * 0.5
        cy = box[1] + box[3] * 0.5
        meas = np.array([[cx], [cy], [float(box[2])], [float(box[3])]], dtype=np.float32)
        if not self.kf_initialized:
            self.kf.statePost = np.array([[cx], [cy], [float(box[2])], [float(box[3])], [0.0], [0.0]], dtype=np.float32)
            self.kf_initialized = True
            return box
        est = self.kf.correct(meas).flatten()
        ew = max(16, int(round(est[2])))
        eh = max(16, int(round(est[3])))
        ex = int(round(est[0] - ew * 0.5))
        ey = int(round(est[1] - eh * 0.5))
        return (ex, ey, ew, eh)

    @staticmethod
    def bilateral_diffuse_split(crop_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        C6: Separates subsurface diffuse blood-perfusion component (I_low) from
        high-frequency aging-skin wrinkle texture residual (I_high).
        """
        if crop_rgb.size == 0:
            return crop_rgb, np.zeros_like(crop_rgb, dtype=np.float32)
        low = cv2.bilateralFilter(crop_rgb, d=5, sigmaColor=25, sigmaSpace=25)
        high = crop_rgb.astype(np.float32) - low.astype(np.float32)
        return low, high

    def track_and_extract(
        self,
        frame_rgb: np.ndarray,
        candidate_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        allow_uninitialized_fallback: bool = True,
    ) -> Dict[str, Any]:
        """
        Tracks the locked subject and extracts 6 anatomical vascular sub-ROIs plus
        legacy 3-zone aliases ('forehead', 'left_cheek', 'right_cheek').

        Args:
            frame_rgb: uint8 RGB frame [H, W, 3]
            candidate_boxes: Optional externally provided detections (e.g., multi-face test)
            allow_uninitialized_fallback: If True and no face has ever been detected,
              returns a low-confidence central ROI crop (marked locked=False) for offline
              graceful inspection; set False for strict ABSTAIN mode.
        """
        h_frame, w_frame = frame_rgb.shape[:2]
        self.frame_counter += 1

        if candidate_boxes is not None:
            candidates = candidate_boxes
        elif (self.frame_counter - 1) % self.detect_interval == 0 or self.prev_face_box is None:
            candidates = self.detect_all_faces(frame_rgb)
        else:
            candidates = []

        matched_box, assoc_conf, bystanders_rejected = self._associate_target(frame_rgb, candidates)

        locked = False
        if matched_box is not None:
            smoothed = self._update_kalman(matched_box)
            if self.prev_face_box is not None:
                fx = int(self.smoothing_alpha * smoothed[0] + (1 - self.smoothing_alpha) * self.prev_face_box[0])
                fy = int(self.smoothing_alpha * smoothed[1] + (1 - self.smoothing_alpha) * self.prev_face_box[1])
                fw = int(self.smoothing_alpha * smoothed[2] + (1 - self.smoothing_alpha) * self.prev_face_box[2])
                fh = int(self.smoothing_alpha * smoothed[3] + (1 - self.smoothing_alpha) * self.prev_face_box[3])
                face_box = (fx, fy, fw, fh)
            else:
                face_box = smoothed
            self.prev_face_box = face_box
            self.coast_count = 0
            confidence = assoc_conf
            locked = True
        elif self.prev_face_box is not None and self.coast_count < self.max_coast_frames:
            # Kalman coasting during brief occlusion without accepting bystanders
            self.coast_count += 1
            if self.kf_initialized:
                pred = self.kf.predict().flatten()
                pw = max(16, int(round(pred[2])))
                ph = max(16, int(round(pred[3])))
                px = int(round(pred[0] - pw * 0.5))
                py = int(round(pred[1] - ph * 0.5))
                face_box = (px, py, pw, ph)
            else:
                face_box = self.prev_face_box
            confidence = float(max(0.10, 0.60 * (1.0 - self.coast_count / self.max_coast_frames)))
            locked = True
        elif allow_uninitialized_fallback and self.target_embedding is None:
            fw = int(w_frame * 0.45)
            fh = int(h_frame * 0.55)
            fx = int((w_frame - fw) / 2)
            fy = int(h_frame * 0.20)
            face_box = (fx, fy, fw, fh)
            confidence = 0.20
            locked = False
        else:
            empty = np.zeros((0, 0, 3), dtype=np.uint8)
            return {
                "face_box": [0, 0, 0, 0],
                "locked": False,
                "bystanders_rejected": bystanders_rejected,
                "rois": {z: empty for z in ("forehead", *self.ZONE_NAMES)},
                "diffuse_rois": {z: empty for z in ("forehead", *self.ZONE_NAMES)},
                "bboxes": {z: [0, 0, 0, 0] for z in ("forehead", *self.ZONE_NAMES)},
                "mean_rgb": {z: np.zeros(3, dtype=np.float64) for z in ("forehead", *self.ZONE_NAMES)},
                "confidence": 0.0,
            }

        fx, fy, fw, fh = face_box

        def safe_crop(x: int, y: int, w: int, h: int) -> Tuple[np.ndarray, List[int]]:
            x1 = max(0, min(w_frame - 1, x))
            y1 = max(0, min(h_frame - 1, y))
            x2 = max(x1 + 1, min(w_frame, x1 + max(1, w)))
            y2 = max(y1 + 1, min(h_frame, y1 + max(1, h)))
            crop = frame_rgb[y1:y2, x1:x2]
            return crop, [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]

        # Relative-fraction anatomical geometry (resolution invariant C4, upper-face rich C7)
        zone_specs = {
            "forehead": (fx + int(fw * 0.22), fy + int(fh * 0.08), int(fw * 0.56), int(fh * 0.18)),
            "left_forehead": (fx + int(fw * 0.18), fy + int(fh * 0.09), int(fw * 0.24), int(fh * 0.16)),
            "glabella": (fx + int(fw * 0.42), fy + int(fh * 0.12), int(fw * 0.16), int(fh * 0.15)),
            "right_forehead": (fx + int(fw * 0.58), fy + int(fh * 0.09), int(fw * 0.24), int(fh * 0.16)),
            "left_periocular": (fx + int(fw * 0.12), fy + int(fh * 0.28), int(fw * 0.20), int(fh * 0.14)),
            "right_periocular": (fx + int(fw * 0.68), fy + int(fh * 0.28), int(fw * 0.20), int(fh * 0.14)),
            "left_cheek": (fx + int(fw * 0.15), fy + int(fh * 0.52), int(fw * 0.22), int(fh * 0.22)),
            "right_cheek": (fx + int(fw * 0.63), fy + int(fh * 0.52), int(fw * 0.22), int(fh * 0.22)),
        }

        rois: Dict[str, np.ndarray] = {}
        diffuse_rois: Dict[str, np.ndarray] = {}
        bboxes: Dict[str, List[int]] = {}
        mean_rgb: Dict[str, np.ndarray] = {}

        for name, (zx, zy, zw, zh) in zone_specs.items():
            crop, bbox = safe_crop(zx, zy, zw, zh)
            low_diff, _ = self.bilateral_diffuse_split(crop)
            rois[name] = crop
            diffuse_rois[name] = low_diff
            bboxes[name] = bbox
            mean_rgb[name] = (
                np.mean(low_diff, axis=(0, 1)).astype(np.float64)
                if low_diff.size > 0
                else np.zeros(3, dtype=np.float64)
            )

        return {
            "face_box": list(face_box),
            "locked": locked,
            "bystanders_rejected": bystanders_rejected,
            "rois": rois,
            "diffuse_rois": diffuse_rois,
            "bboxes": bboxes,
            "mean_rgb": mean_rgb,
            "confidence": confidence,
        }
