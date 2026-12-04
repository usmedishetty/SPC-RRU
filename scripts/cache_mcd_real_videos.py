"""
Streams real hospital multi-camera videos from HuggingFace (kyegorov/mcd_rppg)
paired with exact meta wall-clock frame timestamps and 100 Hz pulse-oximeter
synchronized PPG arrays (data/mcd_rppg/ppg_sync_npy & db.csv).

Extracts 7-zone YuNet anatomical RGB traces into data/cached_features/mcd_real/*.npz
and immediately removes each downloaded temporary .avi so disk usage remains minimal.
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
import scipy.signal as sps

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing.face_tracker import FacialROITracker
from src.preprocessing.ita import ITASkinClassifier

HF_BASE = "https://huggingface.co/datasets/kyegorov/mcd_rppg/resolve/main"


def _compute_sliding_ppg_hr_trace(ppg: np.ndarray, fps: float) -> Tuple[np.ndarray, float]:
    """Compute instantaneous 10s-window HR trace directly from synchronized contact finger PPG."""
    n = len(ppg)
    nyq = 0.5 * fps
    sos = sps.butter(3, [min(0.65 / nyq, 0.8), min(3.2 / nyq, 0.92)], btype="band", output="sos")
    wb = sps.sosfiltfilt(sos, ppg.astype(np.float64) - np.mean(ppg))
    win = max(90, int(round(fps * 10.0)))
    step = max(15, int(round(fps * 2.0)))
    fb = np.fft.rfftfreq(4096, d=1.0 / fps) * 60.0
    mask = (fb >= 42.0) & (fb <= 178.0)

    centers, hrs = [], []
    for s in range(0, max(1, n - win + 1), step):
        seg = wb[s : min(n, s + win)]
        if len(seg) < 40:
            continue
        xf = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=4096)) ** 2
        hr_pk = float(fb[mask][int(np.argmax(xf[mask]))])
        centers.append(s + 0.5 * len(seg))
        hrs.append(hr_pk)

    if not hrs:
        xf = np.abs(np.fft.rfft(wb * np.hanning(n), n=4096)) ** 2
        pk = float(fb[mask][int(np.argmax(xf[mask]))])
        return np.full(n, pk, dtype=np.float32), pk

    trace = np.interp(np.arange(n, dtype=np.float64), np.array(centers), np.array(hrs)).astype(np.float32)
    return trace, float(np.median(hrs))


def _process_record(
    row_dict: Dict,
    out_dir: Path,
    max_frames: int = 2700,
    dedup_dirs: Optional[List[Path]] = None,
) -> Optional[str]:
    pid = int(row_dict["patient_id"])
    cam = str(row_dict["camera"]).strip()
    view = str(row_dict["view"]).strip()
    vid_rel = str(row_dict["video"]).strip()
    meta_rel = str(row_dict["meta"]).strip()
    state = "after" if "after" in vid_rel else "before"

    fname = f"mcd_real_{pid}_{cam}_{state}.npz"
    out_path = out_dir / fname
    if out_path.exists():
        return None
    for d in dedup_dirs or []:
        if (d / fname).exists():
            return None

    npy_path = ROOT / "data" / "mcd_rppg" / "ppg_sync_npy" / f"mcd__{pid}__{state}_{view}.npy"
    if not npy_path.exists():
        return None
    ppg_sync = np.load(str(npy_path)).astype(np.float32)
    if len(ppg_sync) < 300:
        return None

    tmp_avi = ROOT / "scratch" / f"_mcd_{pid}_{cam}_{state}.avi"
    tmp_avi.parent.mkdir(parents=True, exist_ok=True)
    try:
        # 1. Determine true effective FPS from wall-clock meta timestamps
        fps_true = 30.0
        try:
            rm = requests.get(f"{HF_BASE}/{meta_rel}", timeout=20)
            if rm.status_code == 200:
                lines = [ln.strip() for ln in rm.text.splitlines() if ln.strip()]
                if len(lines) >= 20:
                    t0 = datetime.fromisoformat(lines[0].split(None, 1)[1])
                    t1 = datetime.fromisoformat(lines[-1].split(None, 1)[1])
                    dur = (t1 - t0).total_seconds()
                    if dur > 5.0:
                        fps_true = float((len(lines) - 1) / dur)
        except Exception:
            pass

        # 2. Stream raw video temporarily
        with requests.get(f"{HF_BASE}/{vid_rel}", stream=True, timeout=60) as rv:
            if rv.status_code != 200:
                return None
            with open(tmp_avi, "wb") as f:
                for ch in rv.iter_content(chunk_size=1024 * 1024):
                    if ch:
                        f.write(ch)

        cap = cv2.VideoCapture(str(tmp_avi))
        if not cap.isOpened():
            return None

        tracker = FacialROITracker(
            detect_interval=20,
            yunet_model_path=str(ROOT / "models" / "pretrained" / "face_detection_yunet_2023mar.onnx"),
        )
        zone_keys = [
            "zone_forehead",
            "zone_left_forehead",
            "zone_glabella",
            "zone_right_forehead",
            "zone_left_periocular",
            "zone_right_periocular",
            "zone_left_cheek",
            "zone_right_cheek",
        ]
        tracker_names = [
            "forehead",
            "left_forehead",
            "glabella",
            "right_forehead",
            "left_periocular",
            "right_periocular",
            "left_cheek",
            "right_cheek",
        ]
        traces = {k: [] for k in zone_keys}
        confs = []
        ita_vals = []

        limit = min(max_frames, len(ppg_sync))
        idx = 0
        while idx < limit:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = tracker.track_and_extract(rgb)
            confs.append(float(res["confidence"]))
            for zk, tk in zip(zone_keys, tracker_names):
                traces[zk].append(res["mean_rgb"][tk])
            if idx % 150 == 0 and res["rois"]["forehead"].size > 0:
                ita_d, _, _ = ITASkinClassifier.compute_ita(res["rois"]["forehead"])
                ita_vals.append(ita_d)
            idx += 1
        cap.release()

        n = len(traces["zone_forehead"])
        mean_conf = float(np.mean(confs)) if confs else 0.0
        if n < 300 or mean_conf < 0.45:
            return None

        ppg_cut = ppg_sync[:n]
        if float(np.std(ppg_cut)) < 1e-4:
            return None
        gt_hr_trace, gt_hr_med = _compute_sliding_ppg_hr_trace(ppg_cut, fps=fps_true)
        if not (42.0 <= gt_hr_med <= 178.0):
            return None

        arr_dict = {k: np.array(v, dtype=np.float32) for k, v in traces.items()}
        ita_deg = float(np.median(ita_vals)) if ita_vals else 35.0
        _, _, fitz_idx = ITASkinClassifier.ita_to_stratum(ita_deg)

        age = float(row_dict.get("age", 30.0) if pd.notna(row_dict.get("age")) else 30.0)
        spo2 = float(row_dict.get("saturation", 98.0) if pd.notna(row_dict.get("saturation")) else 98.0)
        sbp = float(row_dict.get("upper_ap", 120.0) if pd.notna(row_dict.get("upper_ap")) else 120.0)
        dbp = float(row_dict.get("lower_ap", 80.0) if pd.notna(row_dict.get("lower_ap")) else 80.0)

        tmp_out = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            str(tmp_out),
            **arr_dict,
            mean_rgb=arr_dict["zone_forehead"],
            ppg_wave=ppg_cut,
            gt_hr_trace=gt_hr_trace,
            ground_truth_pr=np.float32(gt_hr_med),
            fps=np.float32(fps_true),
            n_frames=np.int32(n),
            locked_fraction=np.float32(mean_conf),
            ita_deg=np.float32(ita_deg),
            fitzpatrick_idx=np.int32(fitz_idx),
            age=np.float32(age),
            ground_truth_spo2=np.float32(spo2),
            ground_truth_sbp=np.float32(sbp),
            ground_truth_dbp=np.float32(dbp),
            subject_id=f"mcd_{pid}",
            dataset="MCD-rPPG-Real",
        )
        os.replace(tmp_out, out_path)
        return f"mcd_{pid}_{cam}_{state}: n={n} fps={fps_true:.2f} HR={gt_hr_med:.1f} age={age:.0f} ITA={ita_deg:.1f}"
    except Exception:
        return None
    finally:
        if tmp_avi.exists():
            try:
                tmp_avi.unlink()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=160, help="Target total cached MCD real videos")
    parser.add_argument("--workers", type=int, default=4, help="Parallel streaming workers")
    parser.add_argument("--max-frames", type=int, default=2400, help="Max frames per video (80s @ 30fps)")
    parser.add_argument("--out-subdir", type=str, default="mcd_real", help="Output folder under data/cached_features/")
    parser.add_argument("--priority-extreme", action="store_true", help="Prioritize extreme HR (<65 or >100) and post-exercise clips")
    args = parser.parse_args()

    from scripts.train_clinical_omniphys import collect_quality_real_recordings, get_subject_group_id
    _, held_files = collect_quality_real_recordings(True, True, True, True)
    test_gids = {get_subject_group_id(p) for p in held_files}

    base_cache = ROOT / "data" / "cached_features"
    out_dir = base_cache / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    primary_dir = base_cache / "mcd_real"
    dedup_dirs = [primary_dir] if out_dir != primary_dir and primary_dir.exists() else []
    existing_here = len(list(out_dir.glob("*.npz")))
    existing_total = len({p.name for p in list(out_dir.glob("*.npz")) + (list(primary_dir.glob("*.npz")) if primary_dir.exists() else [])})
    if existing_total >= args.target:
        print(f"MCD real cache already has {existing_total} >= {args.target} files.")
        return

    db = pd.read_csv(str(ROOT / "data" / "mcd_rppg" / "db.csv"))
    # Prioritize compact USBVideo (28 MB, off-axis) + FullHDwebcam (77 MB, front)
    sub = db[db["camera"].isin(["USBVideo", "FullHDwebcam"])].copy()
    sub["is_elderly"] = (sub["age"].fillna(30.0) >= 45.0).astype(int)
    sub["is_usb"] = (sub["camera"] == "USBVideo").astype(int)
    if args.priority_extreme:
        p_val = sub["pulse"].fillna(80.0)
        sub["is_ext_hr"] = ((p_val < 65.0) | (p_val > 100.0)).astype(int)
        sub["is_after"] = (sub["step"].astype(str) == "after").astype(int)
        sub = sub.sort_values(
            by=["is_elderly", "is_ext_hr", "is_after", "is_usb", "patient_id", "video"],
            ascending=[False, False, False, False, True, True],
        )
    else:
        sub = sub.sort_values(by=["is_elderly", "is_usb", "patient_id", "video"], ascending=[False, False, True, True])

    already = {p.name for p in out_dir.glob("*.npz")}
    for d in dedup_dirs:
        already.update(p.name for p in d.glob("*.npz"))

    pending_rows = []
    for _, r in sub.iterrows():
        pid = int(r["patient_id"])
        cam = str(r["camera"]).strip()
        state = "after" if "after" in str(r["video"]).strip() else "before"
        if f"mcd_{pid}" in test_gids or f"mcd_real_{pid}" in test_gids:
            continue
        if f"mcd_real_{pid}_{cam}_{state}.npz" not in already:
            pending_rows.append(r.to_dict())

    print(
        f"Streaming real MCD-rPPG hospital videos ({existing_total} total cached, {existing_here} in {args.out_subdir}, target={args.target}, "
        f"workers={args.workers})...",
        flush=True,
    )

    cached = existing_total
    need = max(0, args.target - existing_total)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futs = [pool.submit(_process_record, rd, out_dir, args.max_frames, dedup_dirs) for rd in pending_rows[: need * 2 + 40]]
    try:
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                cached += 1
                print(f"  [{cached}/{args.target}] {res}", flush=True)
                if cached >= args.target:
                    break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    print(f"Done! Total cached in {args.out_subdir}: {len(list(out_dir.glob('*.npz')))}")


if __name__ == "__main__":
    main()
