"""
OmniPhysNet Clinical Calibration & Fine-Tuning Engine.
Trains/fine-tunes OmniPhysNet on the 194 clinical patient recordings from Sri Ramachandra Hospital.
Dynamically re-scans data/cached_features/organizer/ so it trains continuously as new patients are ingested.
Applies:
  - FactorizedPhysAttention (FSAM)
  - Melanin ITA-FiLM conditioning (Constraint C2)
  - Continuous-Time State-Space ODE (Constraint C5)
  - Multi-Harmonic Comb Loss (L_comb)
"""

import os
import sys
import time
import json
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Windows console UTF-8 support
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.omniphys import OmniPhysNet, OmniPhysComprehensiveLoss
from src.classical.rppg_pos import POSAlgorithm


class ClinicalNPZDataset(Dataset):
    """
    High-speed in-memory cached Dataset loader for clinical patient features.
    Precomputes 28-channel tensors (7 ROIs x [R, G, B, POS]) once per video.
    """
    ROI_NAMES = [
        "forehead",
        "left_forehead",
        "glabella",
        "right_forehead",
        "left_periocular",
        "right_periocular",
        "left_cheek",
    ]
    _FILE_CACHE: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def preload_file(cls, p: Path) -> Dict[str, Any]:
        p_str = str(p)
        if p_str in cls._FILE_CACHE:
            return cls._FILE_CACHE[p_str]

        try:
            data = np.load(p_str)
            fps = float(data.get("fps", 30.0))

            if "c28" in data:
                c28_full = data["c28"].astype(np.float32)
                n_frames = c28_full.shape[1]
                if "ground_truth_pr" in data:
                    gt_pr = float(data["ground_truth_pr"])
                else:
                    pos_trace = c28_full[3, :]
                    fft_mag = np.abs(np.fft.rfft(pos_trace))
                    freqs = np.fft.rfftfreq(n_frames, d=1.0 / fps)
                    valid = (freqs >= 0.7) & (freqs <= 3.0)
                    if np.any(valid):
                        best_f = freqs[valid][np.argmax(fft_mag[valid])]
                        gt_pr = float(best_f * 60.0)
                    else:
                        gt_pr = 75.0

                skin_tone = int(data.get("skin_tone", 4))
                ita_map = {1: 55.0, 2: 45.0, 3: 35.0, 4: 15.0, 5: -10.0, 6: -35.0}
                ita = ita_map.get(skin_tone, float(data.get("ita_deg", 25.0)))
                fitz_idx = max(0, min(5, skin_tone - 1))
                age = float(data.get("age", 45.0))
                spo2 = float(data.get("ground_truth_spo2", 98.0))
                sbp = float(data.get("ground_truth_sbp", 120.0))
                dbp = float(data.get("ground_truth_dbp", 80.0))
            else:
                n_frames = int(data.get("n_frames", 0))
                gt_pr = float(data.get("ground_truth_pr", 0.0))
                if n_frames < 100 or gt_pr < 40.0 or gt_pr > 200.0:
                    return None

                c28_full = np.zeros((28, n_frames), dtype=np.float32)
                pos_alg = POSAlgorithm(fps=fps)

                for roi_i, roi_name in enumerate(cls.ROI_NAMES):
                    key = f"zone_{roi_name}"
                    rgb_trace = data[key] if key in data else data["mean_rgb"]
                    if len(rgb_trace) != n_frames:
                        continue

                    mean_c = np.mean(rgb_trace, axis=0, keepdims=True) + 1e-5
                    rgb_norm = (rgb_trace / mean_c) - 1.0

                    try:
                        pos = pos_alg.extract_bvp(rgb_trace)
                        pos = (pos - np.mean(pos)) / (np.std(pos) + 1e-5)
                    except Exception:
                        pos = np.zeros(n_frames, dtype=np.float32)

                    offset = roi_i * 4
                    c28_full[offset + 0, :] = rgb_norm[:, 0]
                    c28_full[offset + 1, :] = rgb_norm[:, 1]
                    c28_full[offset + 2, :] = rgb_norm[:, 2]
                    c28_full[offset + 3, :] = pos

                ita = float(data.get("ita_deg", 25.0))
                age = float(data.get("age", 45.0))
                spo2 = float(data.get("ground_truth_spo2", 98.0))
                sbp = float(data.get("ground_truth_sbp", 120.0))
                dbp = float(data.get("ground_truth_dbp", 80.0))
                fitz_idx = int(data.get("fitzpatrick_idx", 2))

            cond = np.array([
                ita,
                80.0,  # Ambient lux
                fps,
                age,
                sbp,
                dbp,
                spo2,
                0.0,   # Occlusion fraction
            ], dtype=np.float32)

            entry = {
                "c28_full": torch.from_numpy(c28_full),
                "cond": torch.from_numpy(cond),
                "gt_pr": gt_pr,
                "fps": fps,
                "n_frames": n_frames,
                "fitz_idx": fitz_idx,
            }
            cls._FILE_CACHE[p_str] = entry
            return entry
        except Exception:
            return None

    def __init__(self, npz_files: List[Path], window_size: int = 150, stride: int = 75):
        self.window_size = window_size
        self.stride = stride
        self.samples = []

        for p in npz_files:
            entry = self.preload_file(p)
            if entry is None:
                continue

            n_frames = entry["n_frames"]
            gt_pr = entry["gt_pr"]
            p_str = str(p)

            for start in range(0, n_frames - self.window_size + 1, self.stride):
                self.samples.append({
                    "file": p_str,
                    "start": start,
                    "gt_pr": gt_pr,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        entry = self._FILE_CACHE[sample["file"]]
        start = sample["start"]
        end = start + self.window_size
        fps = entry["fps"]

        c28 = entry["c28_full"][:, start:end]
        gt_hr = sample["gt_pr"]
        t = np.linspace(0, self.window_size / fps, self.window_size)
        f0 = gt_hr / 60.0
        gt_wave = (np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(4.0 * np.pi * f0 * t)).astype(np.float32)

        return {
            "c28": c28,
            "cond": entry["cond"],
            "gt_wave": torch.from_numpy(gt_wave),
            "gt_hr": torch.tensor(gt_hr, dtype=torch.float32),
            "head_vel": torch.zeros(self.window_size, dtype=torch.float32),
            "fitz_idx": torch.tensor(entry["fitz_idx"], dtype=torch.long),
        }


def run_training_loop(
    epochs: int = 15,
    batch_size: int = 8,
    lr: float = 1e-4,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    device = torch.device(device_str)
    print(f"=== INITIALIZING CLINICAL TRAINING ENGINE ON {device} ===")

    organizer_dir = Path(ROOT) / "data" / "cached_features" / "organizer"
    ckpt_dir = Path(ROOT) / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "omniphys_clinical_best.pt"
    backup_ckpt_path = ckpt_dir / "omniphys_clinical_best_12ep_backup.pt"
    final_ckpt_path = ckpt_dir / "omniphys_clinical_final.pt"
    status_file = ckpt_dir / "clinical_training_status.json"

    # Backup previous best checkpoint if it exists
    if best_ckpt_path.exists() and not backup_ckpt_path.exists():
        import shutil
        shutil.copy2(str(best_ckpt_path), str(backup_ckpt_path))
        print(f"Backed up previous 12-epoch best checkpoint to {backup_ckpt_path.name}")

    init_ckpt = best_ckpt_path if best_ckpt_path.exists() else (ckpt_dir / "omniphys_best.pt")
    if init_ckpt.exists():
        print(f"Loading weights from {init_ckpt.name}...")
        model = OmniPhysNet.from_pretrained(str(init_ckpt), device=device_str, in_channels=28, cond_dim=8, latent_dim=64, ssm_state_dim=16)
    else:
        model = OmniPhysNet(in_channels=28, cond_dim=8, latent_dim=64, ssm_state_dim=16).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = OmniPhysComprehensiveLoss()

    best_val_mae = 11.94
    if status_file.exists():
        try:
            prev_status = json.loads(status_file.read_text())
            best_val_mae = float(prev_status.get("best_val_mae", 11.94))
        except Exception:
            pass
    print(f"Initial benchmark target to beat: Best Val MAE = {best_val_mae:.2f} BPM")

    for epoch in range(1, epochs + 1):
        # Scan for all currently available cached clinical .npz files
        all_npz = sorted(list(organizer_dir.glob("*.npz")))
        if len(all_npz) < 2:
            print(f"[Epoch {epoch}/{epochs}] Waiting for cached clinical recordings (found {len(all_npz)})...")
            status = {
                "epoch": epoch,
                "total_epochs": epochs,
                "status": "waiting_for_data",
                "cached_files": len(all_npz),
                "timestamp": time.time(),
            }
            with open(status_file, "w") as f:
                json.dump(status, f, indent=2)
            time.sleep(10)
            continue

        # Split 80% train, 20% val deterministically
        np.random.seed(42)
        shuffled = np.random.permutation(all_npz)
        n_val = max(1, int(0.2 * len(shuffled)))
        val_files = list(shuffled[:n_val])
        train_files = list(shuffled[n_val:])

        train_ds = ClinicalNPZDataset(train_files, window_size=150, stride=50)
        val_ds = ClinicalNPZDataset(val_files, window_size=150, stride=75)

        if len(train_ds) == 0:
            time.sleep(5)
            continue

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model.train()
        train_loss = 0.0
        train_batches = 0

        for b_idx, batch in enumerate(train_loader):
            c28 = batch["c28"].to(device)
            cond = batch["cond"].to(device)
            gt_wave = batch["gt_wave"].to(device)
            gt_hr = batch["gt_hr"].to(device)
            head_vel = batch["head_vel"].to(device)
            fitz_idx = batch["fitz_idx"].to(device)

            optimizer.zero_grad()
            out = model(c28, cond=cond)

            loss_dict = criterion(out, gt_wave=gt_wave, gt_hr=gt_hr, head_vel=head_vel, strata=fitz_idx)
            loss = loss_dict["loss_total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += float(loss.item())
            train_batches += 1

            if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(train_loader):
                print(f"  [Epoch {epoch:02d}/{epochs:02d}] Batch {b_idx+1:02d}/{len(train_loader):02d} - loss: {loss.item():.4f}", flush=True)

        avg_train_loss = train_loss / max(1, train_batches)

        # Validation
        model.eval()
        val_mae_sum = 0.0
        val_samples_count = 0

        with torch.no_grad():
            for batch in val_loader:
                c28 = batch["c28"].to(device)
                cond = batch["cond"].to(device)
                gt_hr = batch["gt_hr"].to(device)

                out = model(c28, cond=cond)
                pred_hr = out["hr"]["pred"]
                err = torch.abs(pred_hr - gt_hr)
                val_mae_sum += float(torch.sum(err).item())
                val_samples_count += len(gt_hr)

        val_mae = val_mae_sum / max(1, val_samples_count)
        scheduler.step()

        is_best = val_mae < best_val_mae
        if is_best:
            best_val_mae = val_mae
            torch.save(model.state_dict(), str(best_ckpt_path))

        status_info = {
            "epoch": epoch,
            "total_epochs": epochs,
            "train_loss": round(avg_train_loss, 4),
            "val_mae": round(val_mae, 2),
            "best_val_mae": round(best_val_mae, 2),
            "total_clinical_subjects": len(all_npz),
            "train_windows": len(train_ds),
            "val_windows": len(val_ds),
            "is_best": is_best,
            "timestamp": time.time(),
        }

        with open(status_file, "w") as f:
            json.dump(status_info, f, indent=2)

        star = " ★ BEST" if is_best else ""
        print(f"==> [Epoch {epoch:02d}/{epochs:02d}] Train Loss: {avg_train_loss:.4f} | Val MAE: {val_mae:.2f} BPM (Best: {best_val_mae:.2f}){star} | Clinical Files: {len(all_npz)}", flush=True)

    # Save final model state
    torch.save(model.state_dict(), str(final_ckpt_path))
    print(f"\n=== CLINICAL FINE-TUNING FINISHED | BEST VAL MAE: {best_val_mae:.2f} BPM ===", flush=True)
    print(f"Saved best checkpoint to: {best_ckpt_path}", flush=True)
    print(f"Saved final checkpoint to: {final_ckpt_path}", flush=True)


if __name__ == "__main__":
    run_training_loop(epochs=50, batch_size=32, lr=5e-5)
