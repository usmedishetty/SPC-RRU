import cv2
import numpy as np
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch

from src.preprocessing.face_tracker import FacialROITracker
from src.classical.rppg_pos import POSAlgorithm

def process_mmpd_samples():
    gif_dir = Path("external/MMPD_rPPG_dataset/gif")
    gif_files = list(gif_dir.glob("*.gif"))
    print(f"Found {len(gif_files)} MMPD sample video gifs.")

    out_dir = Path("data/cached_features/mmpd")
    out_dir.mkdir(parents=True, exist_ok=True)

    tracker = FacialROITracker(yunet_model_path="models/pretrained/face_detection_yunet_2023mar.onnx")
    zone_names = [
        "forehead", "left_forehead", "glabella",
        "right_forehead", "left_periocular", "right_periocular", "left_cheek"
    ]
    pos_alg = POSAlgorithm(fps=30.0)

    for g_path in gif_files:
        cap = cv2.VideoCapture(str(g_path))
        signals = {zn: [] for zn in zone_names}
        tracker.reset()

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            small = cv2.resize(frame, (640, 480))
            res = tracker.track_and_extract(small)
            mean_rgb_dict = res.get("mean_rgb", {})
            for zn in zone_names:
                signals[zn].append(mean_rgb_dict.get(zn, np.zeros(3, dtype=np.float32)))
        cap.release()

        n_frames = len(signals["forehead"])
        if n_frames < 30:
            continue

        c28 = np.zeros((28, n_frames), dtype=np.float32)
        for i, zn in enumerate(zone_names):
            rgb_arr = np.array(signals[zn], dtype=np.float32)
            mean_c = np.mean(rgb_arr, axis=0, keepdims=True) + 1e-5
            norm_rgb = (rgb_arr / mean_c) - 1.0
            c28[i*4 + 0, :] = norm_rgb[:, 0]
            c28[i*4 + 1, :] = norm_rgb[:, 1]
            c28[i*4 + 2, :] = norm_rgb[:, 2]
            try:
                bvp = pos_alg.extract_bvp(rgb_arr)
                bvp = (bvp - np.mean(bvp)) / (np.std(bvp) + 1e-5)
            except Exception:
                bvp = np.zeros(n_frames, dtype=np.float32)
            c28[i*4 + 3, :] = bvp

        # Identify skin tone from filename
        # LED-low_W is Tone 6 Walking
        stem = g_path.stem
        skin_tone = 4
        if "_W" in stem:
            skin_tone = 6
        elif "_T" in stem:
            skin_tone = 5
        elif "_S" in stem:
            skin_tone = 3

        out_npz = out_dir / f"mmpd_{stem}.npz"
        np.savez_compressed(
            str(out_npz),
            c28=c28,
            n_frames=n_frames,
            fps=30.0,
            skin_tone=skin_tone,
            protocol=stem,
            dataset="MMPD"
        )
        print(f"Processed {stem}: {n_frames} frames, Tone {skin_tone} -> {out_npz.name}")

    print(f"Done! All MMPD samples processed into {out_dir}.")

if __name__ == "__main__":
    process_mmpd_samples()
