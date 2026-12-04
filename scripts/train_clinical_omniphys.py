"""
Quality-First Multi-Domain OmniPhysNet v2 Clinical + UBFC Training Engine
for IEEE SPC 2027 (FaceVitals Round 1).

Core Principles ("Quality > Quantity"):
  1. Canonical 30.0 Hz Uniform Time Grid & 10.0s (300-frame) Windows (6 BPM FFT res).
  2. Bandpassed [0.65, 3.2 Hz] ratio-preserving ROI RMS scaling + fixed Wang RGB POS.
  3. Phase-safe supervision: real CMS50E PPG wave loss ONLY on UBFC (`has_real_wave=1`),
     phase-invariant 71-bin Spectral-Harmonic KL + Freq Target + Huber HR on clinical data.
  4. Patient-disjoint 80/20 splits across Sri Ramachandra Hospital, rppg_biases, and UBFC.
  5. Convergence-based Early Stopping + Lower-LR Polishing Stage driven by unseen
     patient-disjoint Composite Validation MAE (Clean + C1 + C5 + C7).
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as sps
import torch
from torch.utils.data import DataLoader, Dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.classical.filter_bank import PhysiologicalFilterBank
from src.classical.rppg_pos import POSAlgorithm
from src.models.omniphys import OmniPhysComprehensiveLoss, OmniPhysNet

CANONICAL_FS = 30.0
CANONICAL_WINDOW = 300  # 10.0 seconds at 30 Hz
_SOS_CARDIAC = sps.butter(3, [0.65 / (CANONICAL_FS / 2.0), 3.2 / (CANONICAL_FS / 2.0)], btype="band", output="sos")


def resample_1d_or_2d(arr: np.ndarray, src_fps: float, dst_fps: float = CANONICAL_FS) -> np.ndarray:
    """Resample (T, ...) array cleanly from src_fps onto canonical dst_fps grid."""
    n = arr.shape[0]
    if n < 4 or abs(src_fps - dst_fps) <= 0.35:
        return arr.astype(np.float32)
    dur = (n - 1) / max(1.0, float(src_fps))
    n_new = max(8, int(round(dur * dst_fps)) + 1)
    t_old = np.linspace(0.0, dur, n)
    t_new = np.linspace(0.0, dur, n_new)
    flat = arr.reshape(n, -1)
    out = np.stack([np.interp(t_new, t_old, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape((n_new,) + arr.shape[1:]).astype(np.float32)


def bandpass_zero_phase(arr_tc: np.ndarray) -> np.ndarray:
    """Zero-phase [0.65, 3.2 Hz] cardiac bandpass across axis 0 (time)."""
    if arr_tc.shape[0] < 24:
        return (arr_tc - np.mean(arr_tc, axis=0, keepdims=True)).astype(np.float32)
    try:
        return sps.sosfiltfilt(_SOS_CARDIAC, arr_tc.astype(np.float64), axis=0).astype(np.float32)
    except Exception:
        return (arr_tc - np.mean(arr_tc, axis=0, keepdims=True)).astype(np.float32)


def fast_interp_2d(arr_ct: np.ndarray, out_len: int) -> np.ndarray:
    """Vectorized linear resampling along time axis for [C, T_in] -> [C, out_len]."""
    c, n = arr_ct.shape
    if n == out_len:
        return arr_ct.copy()
    pos = np.linspace(0.0, n - 1, out_len, dtype=np.float32)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo)[None, :]
    return (arr_ct[:, lo] * (1.0 - w) + arr_ct[:, hi] * w).astype(np.float32)


def apply_unit_stress(
    c28: np.ndarray,
    cond: np.ndarray,
    rng: np.random.Generator,
    mode: Optional[str] = None,
    stress_profile: str = "default",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply physically scaled C1/C3/C5/C7 degradations to unit-RMS (std ~ 1.0)
    bandpassed 28-channel windows.
    """
    c28 = c28.copy()
    cond = cond.copy()
    W = c28.shape[1]
    head_vel = np.zeros(W, dtype=np.float32)

    if mode is None:
        if stress_profile == "c1c7":
            do_c1 = rng.random() < 0.45
            do_c5 = rng.random() < 0.30
            do_c7 = rng.random() < 0.45
            do_c3 = rng.random() < 0.30
        else:
            do_c1 = rng.random() < 0.35
            do_c5 = rng.random() < 0.25
            do_c7 = rng.random() < 0.30
            do_c3 = rng.random() < 0.25
    else:
        do_c1 = mode == "C1"
        do_c5 = mode == "C5"
        do_c7 = mode == "C7"
        do_c3 = mode == "C3"

    # C2: Darker skin ITA simulation when testing fairness
    if mode == "C2" and cond[0] > -10.0:
        cond[0] = -35.0

    # C1: Low Light (15 - 50 lux) + sensor shot/read noise calibrated to std ~ 1.0 pulse
    if do_c1:
        lux = 20.0 if mode == "C1" else float(rng.uniform(15.0, 50.0))
        noise_std = 0.22 * np.sqrt(50.0 / max(lux, 5.0))
        c28 += rng.normal(0.0, noise_std, size=c28.shape).astype(np.float32)
        cond[1] = lux
    elif mode is None:
        cond[1] = float(rng.uniform(60.0, 140.0))

    # C4: Low resolution QVGA spatial quantization perturbation
    if mode == "C4":
        c28 += rng.normal(0.0, 0.08, size=c28.shape).astype(np.float32)

    # C5: True 10 fps temporal decimation + 2.5 Hz H.264 GOP flicker + notch filter
    if do_c5:
        stride = 3
        t_full = np.arange(W, dtype=np.float32)
        t_sub = np.arange(0, W, stride, dtype=np.float32)
        gop_wave = 0.40 * np.sin(2.0 * np.pi * 2.5 * (t_sub / CANONICAL_FS)).astype(np.float32)
        for ch in range(28):
            sub = c28[ch, ::stride] + (gop_wave if (ch % 4) != 3 else 0.0)
            c28[ch] = np.interp(t_full, t_sub, sub)
        try:
            c28[:24, :] = PhysiologicalFilterBank.remove_codec_gop_flicker(
                c28[:24, :].T, fps=CANONICAL_FS
            ).T
        except Exception:
            pass
        cond[2] = 10.0

    # C7: Surgical Mask Occlusion (zero lower cheek ROI 6, attenuate periocular partially)
    if do_c7:
        occ = 0.50 if mode == "C7" else float(rng.uniform(0.40, 0.65))
        c28[24:28, :] = 0.0
        if mode is None and rng.random() < 0.40:
            c28[16:20, :] *= 0.4
        cond[7] = occ

    # C3: Rigid head motion transient correlated with head_vel
    if do_c3:
        t_s = np.linspace(0.0, W / CANONICAL_FS, W, dtype=np.float32)
        f_mot = 1.1 if mode == "C3" else float(rng.uniform(0.65, 2.2))
        phase = 0.5 if mode == "C3" else float(rng.uniform(0, 6.28))
        mot_amp = 0.55 if mode == "C3" else float(rng.uniform(0.35, 0.80))
        mot_wave = np.sin(2.0 * np.pi * f_mot * t_s + phase)
        for ch in range(28):
            if (ch % 4) != 3:
                c28[ch] += mot_amp * mot_wave
        head_vel = np.abs(np.gradient(mot_wave)).astype(np.float32) * 10.0

    return c28.astype(np.float32), cond.astype(np.float32), head_vel


def get_subject_group_id(p: Path) -> str:
    """Extract base patient identifier so all recordings of one person share train/val fold."""
    stem = p.stem
    if "organizer" in p.parts:
        try:
            d = np.load(str(p), allow_pickle=True)
            if "subject_id" in d:
                sid = str(d["subject_id"])
                parts = sid.split("_")
                return f"org_{parts[0]}_{parts[1]}" if len(parts) >= 2 else f"org_{sid}"
        except Exception:
            pass
        parts = stem.split("_")
        return f"org_{parts[0]}_{parts[1]}" if len(parts) >= 2 else f"org_{stem}"
    if "ubfc" in p.parts or stem.startswith("ubfc_"):
        return f"ubfc_{stem.replace('ubfc_', '')}"
    if stem.startswith("mcd_real_"):
        parts = stem.split("_")
        return f"mcd_{parts[2]}" if len(parts) >= 3 else stem
    if stem.startswith("bias_") or "rppg_biases" in p.parts:
        return stem
    if stem.startswith("video"):
        return f"bias_{stem.split('_')[0]}"
    return stem


class ClinicalNPZDataset(Dataset):
    """
    Unified in-memory dataset loader with canonical 30 Hz resampling, zero-phase
    [0.65, 3.2 Hz] bandpass + ratio-preserving ROI RMS scaling, real UBFC waveforms,
    and unit-calibrated C1-C7 + SPEED_AUG augmentations.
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
    _FILE_CACHE: Dict[str, Optional[Dict[str, Any]]] = {}

    @classmethod
    def preload_file(cls, p: Path) -> Optional[Dict[str, Any]]:
        p_str = str(p)
        if p_str in cls._FILE_CACHE:
            return cls._FILE_CACHE[p_str]

        try:
            data = np.load(p_str, allow_pickle=True)
            fps = float(data["fps"]) if "fps" in data else CANONICAL_FS
            if fps <= 1.0 or fps > 240.0:
                fps = CANONICAL_FS

            has_real_wave = 0.0
            real_wave_30hz = None

            # Branch 1: Precomputed c28 tensor (rppg_biases video*_*.npz)
            if "c28" in data:
                c28_raw = data["c28"].astype(np.float32)
                if "gt_hr" in data:
                    gt_pr = float(data["gt_hr"])
                elif "ground_truth_pr" in data:
                    gt_pr = float(data["ground_truth_pr"])
                else:
                    cls._FILE_CACHE[p_str] = None
                    return None
                if gt_pr < 42.0 or gt_pr > 180.0:
                    cls._FILE_CACHE[p_str] = None
                    return None

                if "cond" in data and len(data["cond"]) >= 8:
                    raw_cond = data["cond"].astype(np.float32)
                    ita = float(raw_cond[0])
                    if abs(fps - CANONICAL_FS) < 0.1 and 5.0 <= float(raw_cond[2]) <= 120.0:
                        fps = float(raw_cond[2])
                else:
                    skin_tone = int(data["skin_tone"]) if "skin_tone" in data else 4
                    ita = {1: 55.0, 2: 45.0, 3: 32.0, 4: 15.0, 5: -12.0, 6: -35.0}.get(skin_tone, 15.0)

                fitz_idx = 4 if ita < -15.0 else (3 if ita < 10.0 else 2)
                c28_res = resample_1d_or_2d(c28_raw.T, src_fps=fps, dst_fps=CANONICAL_FS)  # [T, 28]
                c28_bp = bandpass_zero_phase(c28_res)
                c28_30hz = np.zeros_like(c28_bp.T, dtype=np.float32)
                for roi_i in range(7):
                    o = roi_i * 4
                    rgb_bp = c28_bp[:, o : o + 3]
                    rms_rgb = float(np.sqrt(np.mean(rgb_bp ** 2))) + 1e-6
                    c28_30hz[o : o + 3] = np.tanh((rgb_bp / rms_rgb) / 4.0).T * 4.0
                    pos_bp = c28_bp[:, o + 3]
                    c28_30hz[o + 3] = np.tanh((pos_bp / (float(np.std(pos_bp)) + 1e-6)) / 4.0) * 4.0

                n_frames = c28_30hz.shape[1]
                age = float(data["age"]) if "age" in data else 35.0
                spo2 = float(data["ground_truth_spo2"]) if "ground_truth_spo2" in data else 98.0
                sbp = float(data["ground_truth_sbp"]) if "ground_truth_sbp" in data else 120.0
                dbp = float(data["ground_truth_dbp"]) if "ground_truth_dbp" in data else 80.0

            # Branch 2: Multi-ROI RGB recordings (organizer/*.npz and ubfc/*.npz)
            else:
                n_raw = int(data["n_frames"]) if "n_frames" in data else 0
                gt_pr = float(data["ground_truth_pr"]) if "ground_truth_pr" in data else 0.0
                if n_raw < 90 or gt_pr < 42.0 or gt_pr > 180.0:
                    cls._FILE_CACHE[p_str] = None
                    return None

                sample_trace = data["mean_rgb"].astype(np.float32)
                res_sample = resample_1d_or_2d(sample_trace, src_fps=fps, dst_fps=CANONICAL_FS)
                n_frames = res_sample.shape[0]
                if n_frames < 120:
                    cls._FILE_CACHE[p_str] = None
                    return None

                c28_30hz = np.zeros((28, n_frames), dtype=np.float32)
                pos_alg = POSAlgorithm(fps=CANONICAL_FS)

                for roi_i, roi_name in enumerate(cls.ROI_NAMES):
                    key = f"zone_{roi_name}"
                    rgb_raw = data[key].astype(np.float32) if key in data else sample_trace
                    if len(rgb_raw) != n_raw:
                        rgb_raw = sample_trace
                    rgb_trace = resample_1d_or_2d(rgb_raw, src_fps=fps, dst_fps=CANONICAL_FS)
                    mean_c = np.mean(rgb_trace, axis=0, keepdims=True) + 1e-5
                    rgb_bp = bandpass_zero_phase((rgb_trace / mean_c) - 1.0)
                    roi_rms = float(np.sqrt(np.mean(rgb_bp ** 2))) + 1e-6
                    rgb_scaled = np.tanh((rgb_bp / roi_rms) / 4.0) * 4.0

                    try:
                        pos_raw = pos_alg.extract_bvp(rgb_trace)
                        pos_bp = bandpass_zero_phase(pos_raw)
                        pos_scaled = np.tanh((pos_bp / (float(np.std(pos_bp)) + 1e-6)) / 4.0) * 4.0
                    except Exception:
                        pos_scaled = np.zeros(n_frames, dtype=np.float32)

                    offset = roi_i * 4
                    c28_30hz[offset + 0, :] = rgb_scaled[:, 0]
                    c28_30hz[offset + 1, :] = rgb_scaled[:, 1]
                    c28_30hz[offset + 2, :] = rgb_scaled[:, 2]
                    c28_30hz[offset + 3, :] = pos_scaled

                # Real contact PPG wave supervision when available (UBFC-rPPG)
                if "ppg_wave" in data:
                    w_raw = resample_1d_or_2d(data["ppg_wave"].astype(np.float32), src_fps=fps, dst_fps=CANONICAL_FS)
                    if len(w_raw) == n_frames:
                        w_bp = bandpass_zero_phase(w_raw)
                        real_wave_30hz = (w_bp / (float(np.std(w_bp)) + 1e-6)).astype(np.float32)
                        has_real_wave = 1.0

                ita = float(data["ita_deg"]) if "ita_deg" in data else 15.0
                age = float(data["age"]) if "age" in data else 45.0
                spo2 = float(data["ground_truth_spo2"]) if "ground_truth_spo2" in data else 98.0
                sbp = float(data["ground_truth_sbp"]) if "ground_truth_sbp" in data else 120.0
                dbp = float(data["ground_truth_dbp"]) if "ground_truth_dbp" in data else 80.0
                fitz_idx = int(data["fitzpatrick_idx"]) if "fitzpatrick_idx" in data else 2

            # Pad short clips (< 300 frames) via smooth reflection so every recording is evaluated
            if n_frames < CANONICAL_WINDOW:
                pad_n = CANONICAL_WINDOW - n_frames
                c28_30hz = np.pad(c28_30hz, ((0, 0), (0, pad_n)), mode="reflect").astype(np.float32)
                if real_wave_30hz is not None:
                    real_wave_30hz = np.pad(real_wave_30hz, (0, pad_n), mode="reflect").astype(np.float32)
                n_frames = CANONICAL_WINDOW

            if real_wave_30hz is None:
                real_wave_30hz = c28_30hz[3, :].copy()

            gt_hr_trace = None
            if "gt_hr_trace" in data:
                gt_hr_trace = resample_1d_or_2d(
                    data["gt_hr_trace"].astype(np.float32), src_fps=fps, dst_fps=CANONICAL_FS
                )
                if len(gt_hr_trace) < n_frames:
                    gt_hr_trace = np.pad(gt_hr_trace, (0, n_frames - len(gt_hr_trace)), mode="edge")

            base_cond = np.array(
                [ita, 85.0, CANONICAL_FS, age, sbp, dbp, spo2, 0.0],
                dtype=np.float32,
            )

            entry = {
                "c28_full": c28_30hz,
                "wave_full": real_wave_30hz,
                "gt_hr_trace": gt_hr_trace,
                "has_real_wave": has_real_wave,
                "cond": base_cond,
                "gt_pr": gt_pr,
                "n_frames": n_frames,
                "fitz_idx": fitz_idx,
            }
            cls._FILE_CACHE[p_str] = entry
            return entry
        except Exception:
            cls._FILE_CACHE[p_str] = None
            return None

    def __init__(
        self,
        npz_files: List[Path],
        window_size: int = CANONICAL_WINDOW,
        stride: int = 75,
        augment: bool = False,
        eval_stress_mode: Optional[str] = None,
        stress_profile: str = "default",
    ):
        self.window_size = window_size
        self.stride = stride
        self.augment = augment
        self.eval_stress_mode = eval_stress_mode
        self.stress_profile = stress_profile
        self.samples: List[Dict[str, Any]] = []

        for p in npz_files:
            entry = self.preload_file(p)
            if entry is None:
                continue
            n_frames = entry["n_frames"]
            if n_frames < self.window_size:
                continue
            gt_pr = entry["gt_pr"]
            p_str = str(p)
            for start in range(0, n_frames - self.window_size + 1, self.stride):
                win_hr = (
                    float(np.median(entry["gt_hr_trace"][start : start + self.window_size]))
                    if entry["gt_hr_trace"] is not None
                    else gt_pr
                )
                if 42.0 <= win_hr <= 180.0:
                    self.samples.append({"file": p_str, "start": start, "gt_pr": win_hr})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        entry = self._FILE_CACHE[sample["file"]]
        start = sample["start"]
        n_frames = entry["n_frames"]
        gt_hr = float(sample["gt_pr"])
        cond = entry["cond"].copy()
        has_real = float(entry["has_real_wave"])

        rng = np.random.default_rng() if self.augment else np.random.default_rng(idx + 17)

        # Discontinuity-free temporal SPEED_AUG during training (0.82x .. 1.26x)
        if self.augment and rng.random() < 0.50:
            speed = float(rng.uniform(0.82, 1.26))
            src_len = max(120, int(round(self.window_size * speed)))
            if start + src_len > n_frames:
                src_start = max(0, n_frames - src_len)
                src_len = n_frames - src_start
            else:
                src_start = start
            eff_speed = src_len / float(self.window_size)
            new_hr = gt_hr * eff_speed
            if 44.0 <= new_hr <= 176.0 and src_len >= 120:
                c28 = fast_interp_2d(entry["c28_full"][:, src_start : src_start + src_len], self.window_size)
                wave_win = fast_interp_2d(
                    entry["wave_full"][None, src_start : src_start + src_len], self.window_size
                )[0]
                gt_hr = new_hr
            else:
                c28 = entry["c28_full"][:, start : start + self.window_size].copy()
                wave_win = entry["wave_full"][start : start + self.window_size].copy()
        else:
            c28 = entry["c28_full"][:, start : start + self.window_size].copy()
            wave_win = entry["wave_full"][start : start + self.window_size].copy()

        # Re-normalize window waveform cleanly
        wave_win = (wave_win - np.mean(wave_win)) / (float(np.std(wave_win)) + 1e-6)

        if self.augment or self.eval_stress_mode is not None:
            c28, cond, head_vel = apply_unit_stress(
                c28, cond, rng, mode=self.eval_stress_mode, stress_profile=self.stress_profile
            )
        else:
            head_vel = np.zeros(self.window_size, dtype=np.float32)

        return {
            "c28": torch.from_numpy(c28),
            "cond": torch.from_numpy(cond),
            "gt_wave": torch.from_numpy(wave_win.astype(np.float32)),
            "gt_hr": torch.tensor(gt_hr, dtype=torch.float32),
            "head_vel": torch.from_numpy(head_vel),
            "fitz_idx": torch.tensor(entry["fitz_idx"], dtype=torch.long),
            "has_real_wave": torch.tensor(has_real, dtype=torch.float32),
        }


def _split_groups_by_subject(paths: List[Path], val_frac: float = 0.20, seed: int = 42) -> Tuple[List[Path], List[Path]]:
    groups: Dict[str, List[Path]] = {}
    for p in paths:
        groups.setdefault(get_subject_group_id(p), []).append(p)
    keys = sorted(groups.keys())
    if not keys:
        return [], []
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    n_val = max(1, int(val_frac * len(keys)))
    val_keys = set(keys[i] for i in perm[:n_val])
    tr, va = [], []
    for k, ps in groups.items():
        (va if k in val_keys else tr).extend(ps)
    return sorted(tr), sorted(va)


def collect_quality_real_recordings(
    include_ubfc: bool = True,
    include_mcd: bool = True,
    include_biases: bool = True,
    include_mcd_extra: bool = False,
) -> Tuple[List[Path], List[Path]]:
    """
    Collect verified real camera recordings (Sri Ramachandra Hospital, UBFC-rPPG,
    rppg_biases India/Sierra Leone, and real MCD-rPPG hospital videos),
    partitioned 80/20 strictly by base subject ID per cohort.
    Note: seed=42 splits for organizer, ubfc, biases, and mcd_real are kept invariant;
    optional mcd_real_extra files join tr_all strictly when subject ID is outside test_gids.
    """
    org_files = sorted(list((ROOT / "data" / "cached_features" / "organizer").glob("*.npz")))
    legacy_vids = sorted([p for p in (ROOT / "data" / "cached_features").glob("video*_*.npz")])
    # Preserve exact v2.1 seed=42 patient-disjoint split for organizer (145 train / 47 heldout)
    tr_c, va_c = _split_groups_by_subject(org_files + legacy_vids, val_frac=0.20, seed=42)
    tr_all = [p for p in tr_c if "organizer" in p.parts]
    va_all = [p for p in va_c if "organizer" in p.parts]
    val_legacy_vids = {p.stem.split("_")[0] for p in va_c if p.name.startswith("video")}

    if include_ubfc:
        ubfc_files = sorted(list((ROOT / "data" / "cached_features" / "ubfc").glob("*.npz")))
        if ubfc_files:
            tr_u, va_u = _split_groups_by_subject(ubfc_files, val_frac=0.20, seed=42)
            tr_all.extend(tr_u)
            va_all.extend(va_u)

    if include_biases:
        bias_files = sorted(list((ROOT / "data" / "cached_features" / "rppg_biases").glob("*.npz")))
        if bias_files:
            for p in bias_files:
                if "_India_" in p.name:
                    vid_tok = p.stem.split("_")[-1]
                    (va_all if vid_tok in val_legacy_vids else tr_all).append(p)
            sl_bias = [p for p in bias_files if "_Sierra_Leone_" in p.name]
            tr_sl, va_sl = _split_groups_by_subject(sl_bias, val_frac=0.20, seed=42)
            tr_all.extend(tr_sl)
            va_all.extend(va_sl)

    if include_mcd:
        mcd_files = sorted(list((ROOT / "data" / "cached_features" / "mcd_real").glob("*.npz")))
        if mcd_files:
            tr_m, va_m = _split_groups_by_subject(mcd_files, val_frac=0.20, seed=42)
            tr_all.extend(tr_m)
            va_all.extend(va_m)

    if include_mcd_extra:
        extra_dir = ROOT / "data" / "cached_features" / "mcd_real_extra"
        if extra_dir.exists():
            test_gids = {get_subject_group_id(p) for p in va_all}
            extra_files = sorted(list(extra_dir.glob("*.npz")))
            tr_all.extend(p for p in extra_files if get_subject_group_id(p) not in test_gids)

    return sorted(tr_all), sorted(va_all)


def evaluate_fused_mae(model: OmniPhysNet, loader: Optional[DataLoader], device: torch.device) -> float:
    if loader is None or len(loader.dataset) == 0:
        return 0.0
    model.eval()
    err_sum = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            c28 = batch["c28"].to(device)
            cond = batch["cond"].to(device)
            gt_hr = batch["gt_hr"].to(device)
            out = model(c28, cond=cond)
            err_sum += float(torch.sum(torch.abs(out["hr"]["fused"] - gt_hr)).item())
            count += len(gt_hr)
    return err_sum / max(1, count)


def _evaluate_val_suite(
    model: OmniPhysNet,
    val_loaders: Dict[str, Optional[DataLoader]],
    device: torch.device,
) -> Tuple[float, float, float, float, float, float, float]:
    """Compute C1/C5/C7/MCD/UBFC internal-val MAEs and composite score."""
    m_clean = evaluate_fused_mae(model, val_loaders["clean"], device)
    m_c1 = evaluate_fused_mae(model, val_loaders["c1"], device)
    m_c5 = evaluate_fused_mae(model, val_loaders["c5"], device)
    m_c7 = evaluate_fused_mae(model, val_loaders["c7"], device)
    m_mcd = evaluate_fused_mae(model, val_loaders["mcd"], device)
    m_ubfc = evaluate_fused_mae(model, val_loaders["ubfc"], device)
    m_comp = (
        0.25 * m_clean
        + 0.15 * m_c1
        + 0.15 * m_c5
        + 0.15 * m_c7
        + 0.15 * m_mcd
        + 0.15 * m_ubfc
    )
    return m_clean, m_c1, m_c5, m_c7, m_mcd, m_ubfc, m_comp


def _compute_fold_sample_weights(
    samples: List[Dict[str, Any]],
    balanced_hr_bands: bool = False,
) -> torch.Tensor:
    """Compute patient-domain balanced WeightedRandomSampler weights, optionally inverse-weighting HR bands."""
    def _dom(fp: str) -> str:
        if "ubfc" in fp:
            return "ubfc"
        if "mcd_real" in fp:
            return "mcd"
        if "organizer" in fp:
            return "org"
        return "bias"

    dom_ratios = (
        {"org": 0.34, "ubfc": 0.24, "bias": 0.16, "mcd": 0.26}
        if balanced_hr_bands
        else {"org": 0.36, "ubfc": 0.24, "bias": 0.18, "mcd": 0.22}
    )
    dom_tags = [_dom(s["file"]) for s in samples]
    band_edges = np.array([65.0, 76.0, 88.0, 102.0], dtype=np.float32)

    if balanced_hr_bands:
        band_idx = [int(np.digitize(float(s["gt_pr"]), band_edges)) for s in samples]
        dom_band_counts: Dict[str, List[int]] = {d: [0, 0, 0, 0, 0] for d in dom_ratios}
        dom_totals: Dict[str, int] = {d: 0 for d in dom_ratios}
        for d, b in zip(dom_tags, band_idx):
            dom_band_counts[d][b] += 1
            dom_totals[d] += 1
        dom_band_mult: Dict[str, List[float]] = {}
        for d, counts in dom_band_counts.items():
            n_active = max(1, sum(1 for c in counts if c > 0))
            tot_d = max(1, dom_totals[d])
            dom_band_mult[d] = [
                float(np.clip(tot_d / (n_active * max(1, c)), 0.55, 2.80)) for c in counts
            ]
    else:
        band_idx = []
        dom_band_mult = {}

    raw_w = []
    for i, (s, d) in enumerate(zip(samples, dom_tags)):
        ent_s = ClinicalNPZDataset._FILE_CACHE.get(s["file"])
        age_s = float(ent_s["cond"][3]) if ent_s else 30.0
        if balanced_hr_bands:
            w_mult = dom_band_mult[d][band_idx[i]]
            if age_s >= 45.0:
                w_mult *= 1.30
        else:
            w_mult = 1.0
            if d in ("mcd", "org", "bias") and (age_s >= 45.0 or s["gt_pr"] < 65.0 or s["gt_pr"] > 100.0):
                w_mult = 1.5
        raw_w.append(w_mult)

    dom_sums = {d: max(1e-6, sum(w for w, dt in zip(raw_w, dom_tags) if dt == d)) for d in dom_ratios}
    return torch.tensor(
        [dom_ratios[d] * w / dom_sums[d] for w, d in zip(raw_w, dom_tags)],
        dtype=torch.double,
    )


def _train_phase(
    model: OmniPhysNet,
    train_loader: DataLoader,
    val_loaders: Dict[str, Optional[DataLoader]],
    criterion: OmniPhysComprehensiveLoss,
    device: torch.device,
    lr: float,
    max_epochs: int,
    patience: int,
    best_comp: float,
    ckpt_paths: List[Path],
    status_file: Path,
    phase_name: str,
    epoch_offset: int = 0,
    total_budget: int = 140,
    weight_decay: float = 2e-4,
    input_noise_std: float = 0.0,
    roi_drop_prob: float = 0.0,
    ema_decay: float = 0.0,
) -> Tuple[float, int]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.03)
    no_improve = 0
    ep_executed = 0
    ema_sd = (
        {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ema_decay > 0.0
        else None
    )

    for ep in range(1, max_epochs + 1):
        ep_executed = ep
        global_ep = epoch_offset + ep
        model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            c28 = batch["c28"].to(device)
            cond = batch["cond"].to(device)
            gt_wave = batch["gt_wave"].to(device)
            gt_hr = batch["gt_hr"].to(device)
            head_vel = batch["head_vel"].to(device)
            fitz_idx = batch["fitz_idx"].to(device)
            has_real = batch["has_real_wave"].to(device)

            if input_noise_std > 0.0:
                c28 = c28 + torch.randn_like(c28) * input_noise_std
            if roi_drop_prob > 0.0:
                drop_mask = torch.rand(c28.shape[0], device=device) < roi_drop_prob
                if drop_mask.any():
                    zones = torch.randint(1, 7, (int(drop_mask.sum().item()),), device=device)
                    for b_i, z_i in zip(torch.nonzero(drop_mask, as_tuple=False).squeeze(-1).tolist(), zones.tolist()):
                        c28[b_i, z_i * 4 : (z_i + 1) * 4, :] = 0.0

            optimizer.zero_grad()
            preds = model(c28, cond=cond)
            loss_dict = criterion(
                preds,
                gt_wave=gt_wave,
                gt_hr=gt_hr,
                head_vel=head_vel,
                strata=fitz_idx,
                has_real_wave=has_real,
            )
            loss = loss_dict["loss_total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            if ema_sd is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_sd[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                        else:
                            ema_sd[k].copy_(v)

            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(1, n_batches)

        m_clean, m_c1, m_c5, m_c7, m_mcd, m_ubfc, m_comp = _evaluate_val_suite(model, val_loaders, device)
        ema_tag = ""
        save_sd = None
        if ema_sd is not None and ep >= 2:
            cur_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_sd, strict=True)
            e_vals = _evaluate_val_suite(model, val_loaders, device)
            model.load_state_dict(cur_sd, strict=True)
            if e_vals[6] < m_comp:
                m_clean, m_c1, m_c5, m_c7, m_mcd, m_ubfc, m_comp = e_vals
                save_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
                ema_tag = " [EMA]"
            else:
                save_sd = {k: v.detach().cpu().clone() for k, v in cur_sd.items()}
        else:
            save_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        improved = m_comp < best_comp - 1e-4
        if improved:
            best_comp = m_comp
            no_improve = 0
            payload = {
                "model_state_dict": save_sd,
                "arch": model.get_arch_config(),
                "epoch": global_ep,
                "phase": phase_name,
                "val_clean_mae": round(m_clean, 4),
                "val_c1_mae": round(m_c1, 4),
                "val_c5_mae": round(m_c5, 4),
                "val_c7_mae": round(m_c7, 4),
                "val_mcd_mae": round(m_mcd, 4),
                "val_ubfc_mae": round(m_ubfc, 4),
                "composite_val_mae": round(m_comp, 4),
            }
            for cp in ckpt_paths:
                torch.save(payload, str(cp))
            mark = f"★ BEST{ema_tag}"
        else:
            no_improve += 1
            mark = f"wait {no_improve}/{patience}{ema_tag}"

        print(
            f"[{phase_name} Ep {ep:02d}/{max_epochs}] Loss={avg_loss:.4f} | "
            f"Org Clean={m_clean:.2f} C1={m_c1:.2f} C5={m_c5:.2f} C7={m_c7:.2f} | "
            f"MCD={m_mcd:.2f} UBFC_iv={m_ubfc:.2f} Comp={m_comp:.2f} | {mark}",
            flush=True,
        )

        status_data = {
            "phase": phase_name,
            "epoch": global_ep,
            "total_epochs": total_budget,
            "train_loss": round(avg_loss, 4),
            "val_clean_mae": round(m_clean, 2),
            "val_c1_mae": round(m_c1, 2),
            "val_c5_mae": round(m_c5, 2),
            "val_c7_mae": round(m_c7, 2),
            "val_mcd_mae": round(m_mcd, 2),
            "val_ubfc_mae": round(m_ubfc, 2),
            "composite_val_mae": round(m_comp, 2),
            "best_composite_mae": round(best_comp, 2),
            "is_best": bool(improved),
            "timestamp": time.time(),
        }
        tmp_status = status_file.with_suffix(".tmp")
        with open(tmp_status, "w", encoding="utf-8") as f:
            json.dump(status_data, f, indent=2)
        os.replace(tmp_status, status_file)

        if no_improve >= patience:
            print(f"[{phase_name}] Early stopping after {ep} epochs (no improvement for {patience} epochs).", flush=True)
            break

    return best_comp, ep_executed


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split_within_pool(pool_files: List[Path], fold_idx: int, n_folds: int = 5) -> Tuple[List[Path], List[Path]]:
    """Domain-stratified, patient-disjoint fold split strictly inside the 80% training pool."""
    groups_by_dom: Dict[str, Dict[str, List[Path]]] = {}
    for p in pool_files:
        gid = get_subject_group_id(p)
        dom = gid.split("_", 1)[0]
        groups_by_dom.setdefault(dom, {}).setdefault(gid, []).append(p)
    tr, iv = [], []
    for dom in sorted(groups_by_dom.keys()):
        d_groups = groups_by_dom[dom]
        keys = sorted(d_groups.keys())
        dom_seed = 777 + sum(ord(ch) * (i + 1) for i, ch in enumerate(dom))
        rng = np.random.default_rng(dom_seed)
        perm = rng.permutation(len(keys))
        fold_keys = set(keys[perm[i]] for i in range(len(keys)) if (i % n_folds) == fold_idx)
        for k, ps in d_groups.items():
            (iv if k in fold_keys else tr).extend(ps)
    return sorted(tr), sorted(iv)


def run_training_loop(
    epochs: int = 60,
    polish_epochs: int = 25,
    batch_size: int = 64,
    lr: float = 3e-4,
    patience: int = 15,
    n_ensemble_folds: int = 5,
    arch_version: str = "v3",
    include_mcd_extra: bool = False,
    init_prefix: Optional[str] = None,
    save_tag: Optional[str] = None,
    num_samples_per_epoch: int = 6000,
    stress_profile: str = "default",
    roi_drop_prob: Optional[float] = None,
    prior_scale_override: Optional[float] = None,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    device = torch.device(device_str)
    arch_l = arch_version.lower()
    is_v5 = arch_l == "v5"
    is_v4 = arch_l in ("v4", "v5")
    is_v3 = arch_l in ("v3", "v4", "v5")
    hr_bin_w = 1 if is_v3 else 2
    use_cm_chrom = is_v3
    clean_spec_bp = is_v4
    spec_temp = 2.2 if is_v5 else (2.0 if is_v4 else 1.0)
    prior_scale = float(prior_scale_override) if prior_scale_override is not None else (0.20 if is_v5 else 1.0)
    bin_proj_scale = 0.70 if is_v5 else 0.5
    wave_proj_scale = 0.60 if is_v5 else 0.5
    direct_hr_blend = 0.05 if is_v5 else 0.15
    tag_ver = save_tag if save_tag else ("v5" if is_v5 else ("v4" if is_v4 else ("v3" if is_v3 else "v2")))
    tag = (
        f"{tag_ver.upper()} (141-bin + CHROM + CleanBP-PSD + PriorSuppress)"
        if is_v5
        else (
            f"{tag_ver.upper()} (141-bin + CHROM + CleanBP-PSD)"
            if is_v4
            else (f"{tag_ver.upper()} (141-bin + CHROM, In-Phase)" if is_v3 else "V2.1")
        )
    )
    print(f"=== INITIALIZING RANK-1 OMNIPHYS {tag} ({n_ensemble_folds}-FOLD ENSEMBLE) ON {device} ===", flush=True)

    ckpt_dir = ROOT / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_alias_path = ckpt_dir / f"omniphys_{tag_ver}_rank1_best.pt"
    quality_ckpt_path = ckpt_dir / "omniphys_round1_quality_best.pt"
    cont_ckpt_path = ckpt_dir / "omniphys_continuous_best.pt"
    status_file = ckpt_dir / "clinical_training_status.json"

    tr_pool, test_files = collect_quality_real_recordings(
        include_ubfc=True,
        include_mcd=True,
        include_biases=True,
        include_mcd_extra=include_mcd_extra,
    )
    clin_test = [p for p in test_files if "organizer" in p.parts]
    ubfc_test = [p for p in test_files if "ubfc" in p.parts]
    mcd_test = [p for p in test_files if "mcd_real" in p.parts]
    bias_test = [p for p in test_files if "rppg_biases" in p.parts]
    print(
        f"Master Cohort -> Train Pool: {len(tr_pool)} | Held-Out Test: "
        f"{len(clin_test)} org + {len(ubfc_test)} ubfc + {len(mcd_test)} mcd_real + {len(bias_test)} rppg_biases",
        flush=True,
    )

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as pre_pool:
        list(pre_pool.map(ClinicalNPZDataset.preload_file, tr_pool))

    fold_scores = []
    overall_best_comp = 1e9
    criterion = OmniPhysComprehensiveLoss(
        fs=CANONICAL_FS,
        hr_bin_w=hr_bin_w,
        bin_sigma=1.25 if is_v5 else (1.5 if is_v3 else 2.5),
        lambda_octave=0.35 if is_v3 else 0.0,
        lambda_fairness=0.30 if is_v5 else 0.25,
    ).to(device)

    for fold_idx in range(n_ensemble_folds):
        fold_seed = 42 + fold_idx * 101
        _set_seed(fold_seed)
        prefix = f"omniphys_{tag_ver}_fold"
        fold_ckpt = ckpt_dir / f"{prefix}{fold_idx}.pt"

        fold_tr, fold_iv = _split_within_pool(tr_pool, fold_idx=fold_idx, n_folds=5)
        org_iv = [p for p in fold_iv if "organizer" in p.parts]
        mcd_iv = [p for p in fold_iv if (any("mcd_real" in pt for pt in p.parts) or "rppg_biases" in p.parts)]
        ubfc_iv = [p for p in fold_iv if "ubfc" in p.parts]
        train_ds = ClinicalNPZDataset(
            fold_tr, window_size=CANONICAL_WINDOW, stride=75, augment=True, stress_profile=stress_profile
        )
        iv_clean_ds = ClinicalNPZDataset(org_iv, window_size=CANONICAL_WINDOW, stride=90, augment=False)
        iv_c1_ds = ClinicalNPZDataset(org_iv, window_size=CANONICAL_WINDOW, stride=90, augment=False, eval_stress_mode="C1")
        iv_c5_ds = ClinicalNPZDataset(org_iv, window_size=CANONICAL_WINDOW, stride=90, augment=False, eval_stress_mode="C5")
        iv_c7_ds = ClinicalNPZDataset(org_iv, window_size=CANONICAL_WINDOW, stride=90, augment=False, eval_stress_mode="C7")
        iv_mcd_ds = ClinicalNPZDataset(mcd_iv, window_size=CANONICAL_WINDOW, stride=600, augment=False) if mcd_iv else None
        iv_ubfc_ds = ClinicalNPZDataset(ubfc_iv, window_size=CANONICAL_WINDOW, stride=90, augment=False) if ubfc_iv else None

        sample_weights = _compute_fold_sample_weights(train_ds.samples, balanced_hr_bands=is_v5)
        sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=min(num_samples_per_epoch, len(train_ds)), replacement=True
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=True, num_workers=0)
        val_loaders = {
            "clean": DataLoader(iv_clean_ds, batch_size=128, shuffle=False, num_workers=0),
            "c1": DataLoader(iv_c1_ds, batch_size=128, shuffle=False, num_workers=0),
            "c5": DataLoader(iv_c5_ds, batch_size=128, shuffle=False, num_workers=0),
            "c7": DataLoader(iv_c7_ds, batch_size=128, shuffle=False, num_workers=0),
            "mcd": DataLoader(iv_mcd_ds, batch_size=128, shuffle=False, num_workers=0) if iv_mcd_ds else None,
            "ubfc": DataLoader(iv_ubfc_ds, batch_size=128, shuffle=False, num_workers=0) if iv_ubfc_ds else None,
        }

        print(
            f"\n--- Fold {fold_idx + 1}/{n_ensemble_folds} (seed={fold_seed}) | "
            f"Train={len(fold_tr)} rec ({len(train_ds)} win) | "
            f"Internal Val: {len(org_iv)} org + {len(mcd_iv)} mcd/bias + {len(ubfc_iv)} ubfc ---",
            flush=True,
        )
        model = OmniPhysNet(
            in_channels=28,
            cond_dim=8,
            latent_dim=64,
            ssm_state_dim=16,
            hr_bin_w=hr_bin_w,
            use_cm_chrom=use_cm_chrom,
            clean_spec_bp=clean_spec_bp,
            spec_temp=spec_temp,
            prior_scale=prior_scale,
            bin_proj_scale=bin_proj_scale,
            wave_proj_scale=wave_proj_scale,
            direct_hr_blend=direct_hr_blend,
        ).to(device)
        if init_prefix:
            init_ckpt = ckpt_dir / f"{init_prefix}{fold_idx}.pt"
            if init_ckpt.exists():
                ck0 = torch.load(str(init_ckpt), map_location=device_str, weights_only=True)
                model.load_state_dict(ck0["model_state_dict"], strict=False)
                print(f"  [WarmStart] Initialized Fold {fold_idx} from {init_ckpt.name}", flush=True)
        best_fold_comp = 1e9
        wd_use = 5e-4 if is_v5 else 2e-4
        noise_use = 0.03 if is_v5 else 0.0
        drop_use = (
            float(roi_drop_prob)
            if roi_drop_prob is not None
            else (0.14 if stress_profile == "c1c7" else (0.10 if is_v5 else 0.0))
        )
        ema_s1 = 0.995 if is_v5 else 0.0
        ema_s2 = 0.990 if is_v5 else 0.0
        best_fold_comp, used_ep = _train_phase(
            model=model,
            train_loader=train_loader,
            val_loaders=val_loaders,
            criterion=criterion,
            device=device,
            lr=lr,
            max_epochs=epochs,
            patience=patience,
            best_comp=best_fold_comp,
            ckpt_paths=[fold_ckpt],
            status_file=status_file,
            phase_name=f"Fold{fold_idx}-S1",
            epoch_offset=0,
            total_budget=epochs + polish_epochs,
            weight_decay=wd_use,
            input_noise_std=noise_use,
            roi_drop_prob=drop_use,
            ema_decay=ema_s1,
        )

        if polish_epochs > 0 and fold_ckpt.exists():
            ck = torch.load(str(fold_ckpt), map_location=device_str, weights_only=True)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            best_fold_comp, _ = _train_phase(
                model=model,
                train_loader=train_loader,
                val_loaders=val_loaders,
                criterion=criterion,
                device=device,
                lr=lr * 0.20,
                max_epochs=polish_epochs,
                patience=max(10, patience - 4),
                best_comp=best_fold_comp,
                ckpt_paths=[fold_ckpt],
                status_file=status_file,
                phase_name=f"Fold{fold_idx}-S2",
                epoch_offset=used_ep,
                total_budget=used_ep + polish_epochs,
                weight_decay=wd_use,
                input_noise_std=noise_use * 0.5,
                roi_drop_prob=drop_use,
                ema_decay=ema_s2,
            )

        fold_scores.append(best_fold_comp)
        if best_fold_comp < overall_best_comp and fold_ckpt.exists():
            overall_best_comp = best_fold_comp
            best_payload = torch.load(str(fold_ckpt), map_location="cpu", weights_only=True)
            targets = (best_alias_path,) if save_tag else (best_alias_path, quality_ckpt_path, cont_ckpt_path)
            for cp in targets:
                torch.save(best_payload, str(cp))

    print(
        f"\n=== ALL {n_ensemble_folds} FOLDS COMPLETE! Fold Comp MAEs={[round(s,2) for s in fold_scores]} | "
        f"Best Single Fold={overall_best_comp:.2f} BPM ===",
        flush=True,
    )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="v3", choices=["v2", "v3", "v4", "v5"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--polish", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--include-mcd-extra", action="store_true")
    ap.add_argument("--init-prefix", type=str, default=None)
    ap.add_argument("--save-tag", type=str, default=None)
    ap.add_argument("--num-samples", type=int, default=6000)
    ap.add_argument("--stress-profile", type=str, default="default", choices=["default", "c1c7"])
    ap.add_argument("--roi-drop-prob", type=float, default=None)
    ap.add_argument("--prior-scale", type=float, default=None)
    args = ap.parse_args()
    run_training_loop(
        epochs=args.epochs,
        polish_epochs=args.polish,
        lr=args.lr,
        n_ensemble_folds=args.folds,
        arch_version=args.arch,
        include_mcd_extra=args.include_mcd_extra,
        init_prefix=args.init_prefix,
        save_tag=args.save_tag,
        num_samples_per_epoch=args.num_samples,
        stress_profile=args.stress_profile,
        roi_drop_prob=args.roi_drop_prob,
        prior_scale_override=args.prior_scale,
    )
