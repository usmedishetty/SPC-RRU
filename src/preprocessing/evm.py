"""
Eulerian Video Magnification (EVM) for Physiological Motion & Pulse Amplification.
Based on Wu et al., "Eulerian Video Magnification for Revealing Subtle Changes in the World", ACM TOG / SIGGRAPH 2012.
Used to magnify subtle skin color oscillations (pulse wave) in demo video exports.
"""

import cv2
import numpy as np
from scipy.signal import butter, sosfilt


class EulerianVideoMagnifier:
    """
    Eulerian Video Magnification engine for cardiac pulse visibility enhancement.
    Decomposes frames into a spatial Gaussian pyramid, applies a temporal bandpass filter,
    amplifies the bandpassed color variation by a scaling factor alpha, and reconstructs.
    """

    def __init__(
        self,
        lowcut_hz: float = 0.7,
        highcut_hz: float = 3.0,
        amplification_factor: float = 40.0,
        pyramid_levels: int = 3,
    ):
        self.lowcut_hz = lowcut_hz
        self.highcut_hz = highcut_hz
        self.alpha = amplification_factor
        self.levels = pyramid_levels

    def _build_gaussian_pyramid(self, frame: np.ndarray) -> list:
        pyramid = [frame]
        curr = frame
        for _ in range(self.levels):
            curr = cv2.pyrDown(curr)
            pyramid.append(curr)
        return pyramid

    def _reconstruct_from_pyramid(self, pyramid: list) -> np.ndarray:
        curr = pyramid[-1]
        for level in reversed(pyramid[:-1]):
            curr = cv2.pyrUp(curr)
            curr = cv2.resize(curr, (level.shape[1], level.shape[0]))
        return curr

    def magnify_video(
        self,
        input_video_path: str,
        output_video_path: str,
        fps_override: float = None,
    ) -> bool:
        """
        Magnifies temporal color oscillations in a video file and writes the magnified MP4.
        """
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            return False

        fps = fps_override if fps_override else cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0

        frames_top = []
        raw_frames = []

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            raw_frames.append(frame_bgr)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            pyr = self._build_gaussian_pyramid(frame_rgb)
            frames_top.append(pyr[-1])

        cap.release()

        T = len(raw_frames)
        if T < 15:
            return False

        frames_top = np.array(frames_top)  # [T, H_top, W_top, 3]

        # Design causal/zero-phase bandpass filter
        nyq = 0.5 * fps
        low = min(0.95, max(0.01, self.lowcut_hz / nyq))
        high = min(0.99, max(low + 0.05, self.highcut_hz / nyq))
        sos = butter(2, [low, high], btype='bandpass', output='sos')

        # Filter along temporal axis
        filtered = sosfilt(sos, frames_top, axis=0)

        # Write output video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        H, W = raw_frames[0].shape[:2]
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (W, H))

        for i in range(T):
            # Upsample bandpassed variation to original frame size
            bandpassed_up = cv2.resize(filtered[i], (W, H), interpolation=cv2.INTER_LINEAR)
            # Add amplified variation to original raw frame
            rec = raw_frames[i].astype(np.float32) + (self.alpha * bandpassed_up * 255.0)
            rec_bgr = np.clip(rec, 0, 255).astype(np.uint8)
            out.write(rec_bgr)

        out.release()
        return True
