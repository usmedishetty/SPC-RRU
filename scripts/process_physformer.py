import cv2
import numpy as np
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch

from src.preprocessing.face_tracker import FacialROITracker
from src.classical.rppg_pos import POSAlgorithm
from src.models.omniphys import OmniPhysNet

def process_physformer_p10():
    img_dir = Path("data/physformer_p10/p10/v1/source1")
    img_files = sorted(list(img_dir.glob("*.png")))
    print(f"Found {len(img_files)} frames in PhysFormer p10.")

    tracker = FacialROITracker(yunet_model_path="models/pretrained/face_detection_yunet_2023mar.onnx")
    zone_names = [
        "forehead", "left_forehead", "glabella",
        "right_forehead", "left_periocular", "right_periocular", "left_cheek"
    ]
    signals = {zn: [] for zn in zone_names}

    for idx, img_path in enumerate(img_files):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        small = cv2.resize(frame, (640, 480))
        res = tracker.track_and_extract(small)
        mean_rgb_dict = res.get("mean_rgb", {})
        for zn in zone_names:
            signals[zn].append(mean_rgb_dict.get(zn, np.zeros(3, dtype=np.float32)))

    # Compute POS and construct 28-channel array
    n_frames = len(signals["forehead"])
    pos_alg = POSAlgorithm(fps=30.0)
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

    out_dir = Path("data/cached_features/physformer")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "p10_source1.npz"
    np.savez_compressed(
        str(out_npz),
        c28=c28,
        n_frames=n_frames,
        fps=30.0,
        dataset="physformer_p10"
    )
    print(f"Saved {out_npz} ({c28.shape})")

    # Run inference with champion checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = "models/checkpoints/omniphys_round1_champion.pt"
    model = OmniPhysNet.from_pretrained(ckpt, device=device)
    model.eval()

    # Window of 150 frames
    window = c28[:, :150]
    x_t = torch.from_numpy(window).unsqueeze(0).to(device)
    c_t = torch.tensor([[35.0, 100.0, 30.0, 25.0, 120.0, 80.0, 98.0, 0.0]], device=device)
    dt_t = torch.full((1, 150), 1.0/30.0, device=device)

    with torch.no_grad():
        out = model(x_t, cond=c_t, delta_t=dt_t)
        hr_pred = out["hr"]["pred"].item()
        hr_unc = out["hr"]["unc"].item()

    print(f"★ OmniPhysNet Estimated HR on PhysFormer p10: {hr_pred:.2f} BPM (Uncertainty: {hr_unc:.2f})")

if __name__ == "__main__":
    process_physformer_p10()
