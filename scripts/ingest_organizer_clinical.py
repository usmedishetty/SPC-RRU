"""
Organizer Clinical Dataset Streaming & Feature Ingestion Engine.
Downloads/streams 194 patient videos from Sri Ramachandra Hospital (provided by SP Cup organizers),
extracts 8-Zone Anatomical Vascular ROIs, calculates ITA dermatological conditioning,
and saves lightweight cached features (.npz) with zero disk bloat.
"""

import os
import sys
import time
import json
import urllib.request
import re
from pathlib import Path
import pandas as pd
import numpy as np
import cv2

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.face_tracker import FacialROITracker
from src.preprocessing.ita import ITASkinClassifier


def extract_drive_id(url: str) -> str:
    """Extracts Google Drive file ID from standard shareable links."""
    m = re.search(r'/d/([a-zA-Z0-9_-]+)', url)
    if m:
        return m.group(1)
    m = re.search(r'id=([a-zA-Z0-9_-]+)', url)
    if m:
        return m.group(1)
    return ""


def download_with_retry(file_id: str, dest_path: Path, max_retries: int = 3) -> bool:
    """Downloads Google Drive file with retry and streaming verification."""
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, 'wb') as out_f:
                if resp.status != 200:
                    time.sleep(attempt * 2)
                    continue
                # Stream copy in 64KB blocks
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
            if dest_path.exists() and dest_path.stat().st_size > 100000:
                return True
        except Exception as e:
            if attempt == max_retries:
                print(f"  [ERROR] Download failed for {file_id}: {e}")
            time.sleep(attempt * 2)
    return False


def process_video_and_extract(
    video_path: Path,
    tracker: FacialROITracker,
    meta_row: dict,
    out_npz_path: Path,
) -> bool:
    """Extracts 8-zone vascular signals, ITA, and saves cached feature npz."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    zone_names = list(FacialROITracker.ZONE_NAMES) + ["forehead"]
    signals = {z: [] for z in zone_names}
    itas = []
    locked_count = 0
    total_frames = 0

    # Limit to at most 900 frames (~30 seconds) per patient for consistent batching
    max_frames = min(900, n_frames if n_frames > 0 else 900)

    while total_frames < max_frames:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        # Downsample to 640x480 for 65+ fps processing speed while preserving ROI geometry
        small_bgr = cv2.resize(frame_bgr, (640, 480))
        frame_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

        res = tracker.track_and_extract(frame_rgb)
        if res.get('locked', False):
            locked_count += 1

        # Extract zone means
        mean_rgb = res.get('mean_rgb', {})
        for z in zone_names:
            if z in mean_rgb:
                signals[z].append(mean_rgb[z])
            else:
                signals[z].append(np.array([0.0, 0.0, 0.0]))

        # Periodically compute ITA on forehead crop
        if total_frames % 15 == 0 and 'forehead' in res.get('rois', {}):
            fh_crop = res['rois']['forehead']
            if fh_crop.size > 0:
                ita_deg, _, _ = ITASkinClassifier.compute_ita(fh_crop)
                itas.append(ita_deg)

        total_frames += 1

    cap.release()

    if total_frames < 30:
        return False

    # Convert signals to numpy arrays
    arrays = {f"zone_{z}": np.array(signals[z], dtype=np.float32) for z in zone_names}
    mean_forehead = np.array(signals['forehead'], dtype=np.float32)
    median_ita = float(np.median(itas)) if itas else 25.0
    ita_tag, fitz_type, fitz_idx = ITASkinClassifier.ita_to_stratum(median_ita)

    # Clean metadata values
    def safe_float(val, default=0.0):
        try:
            return float(val) if pd.notnull(val) else default
        except:
            return default

    save_dict = {
        **arrays,
        "mean_rgb": mean_forehead,
        "fps": np.float32(fps),
        "n_frames": np.int32(total_frames),
        "locked_fraction": np.float32(locked_count / max(1, total_frames)),
        "ita_deg": np.float32(median_ita),
        "fitzpatrick_idx": np.int32(fitz_idx),
        "ground_truth_pr": np.float32(safe_float(meta_row.get('PR'), 75.0)),
        "ground_truth_spo2": np.float32(safe_float(meta_row.get('SpO2'), 98.0)),
        "ground_truth_sbp": np.float32(safe_float(meta_row.get('BP-SYS'), 120.0)),
        "ground_truth_dbp": np.float32(safe_float(meta_row.get('BP-DIA'), 80.0)),
        "age": np.float32(safe_float(meta_row.get('AGE'), 40.0)),
        "subject_id": str(meta_row.get('ID', 'unknown')),
        "protocol": str(meta_row.get('PROTOCOL', 'Resting')),
        "skin_tone_desc": str(meta_row.get('SKIN TONE', 'Unknown')),
        "gender": str(meta_row.get('GENDER', 'Unknown')),
        "ward": str(meta_row.get('Ward', 'Unknown')),
    }

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_path, **save_dict)
    return True


def main():
    metadata_csv = Path("data/organizer_dataset/organizer_clinical_metadata.csv")
    if not metadata_csv.exists():
        print("Metadata CSV missing:", metadata_csv)
        return

    df = pd.read_csv(metadata_csv)
    print(f"Loaded {len(df)} clinical recordings from {metadata_csv}")

    cache_dir = Path("data/cached_features/organizer")
    cache_dir.mkdir(parents=True, exist_ok=True)

    temp_video_dir = Path("data/organizer_dataset/tmp_stream")
    temp_video_dir.mkdir(parents=True, exist_ok=True)

    progress_file = Path("data/organizer_dataset/extraction_progress.json")
    yunet_path = "models/pretrained/face_detection_yunet_2023mar.onnx"
    tracker = FacialROITracker(yunet_model_path=yunet_path if Path(yunet_path).exists() else None)

    progress = {}
    if progress_file.exists():
        try:
            with open(progress_file, "r") as f:
                progress = json.load(f)
        except Exception:
            progress = {}

    total = len(df)
    processed = 0
    skipped = 0
    failed = 0

    print("=== STARTING CLINICAL DATASET STREAMING INGESTION ===")
    t_start = time.time()

    for idx, row in df.iterrows():
        sid = str(row['ID']).strip()
        link = str(row['Video Link']).strip()
        out_npz = cache_dir / f"{sid}.npz"

        if out_npz.exists() and out_npz.stat().st_size > 1000:
            skipped += 1
            progress[sid] = {"status": "already_cached", "npz": str(out_npz)}
            continue

        file_id = extract_drive_id(link)
        if not file_id:
            print(f"[{idx+1}/{total}] {sid}: Invalid Google Drive link: {link}")
            failed += 1
            continue

        tmp_video = temp_video_dir / f"{sid}.mov"
        print(f"[{idx+1}/{total}] Streaming {sid} (PR: {row.get('PR')} BPM, Tone: {row.get('SKIN TONE')})...")

        ok = download_with_retry(file_id, tmp_video, max_retries=2)
        if not ok:
            print(f"  --> Download failed for {sid}")
            failed += 1
            continue

        tracker.reset()
        ok_proc = process_video_and_extract(tmp_video, tracker, row.to_dict(), out_npz)

        # Delete temporary video immediately to maintain clean disk storage
        if tmp_video.exists():
            try:
                tmp_video.unlink()
            except Exception:
                pass

        if ok_proc:
            processed += 1
            progress[sid] = {
                "status": "success",
                "npz": str(out_npz),
                "gt_pr": float(row.get('PR', 0)),
                "ward": str(row.get('Ward', '')),
                "timestamp": time.time(),
            }
            print(f"  --> Extracted & cached {sid}.npz ({out_npz.stat().st_size / 1024:.1f} KB)")
        else:
            failed += 1
            print(f"  --> Processing failed for {sid}")
            progress[sid] = {"status": "failed"}

        # Save progress every 2 subjects
        if (processed + skipped) % 2 == 0:
            with open(progress_file, "w") as f:
                json.dump(progress, f, indent=2)

    elapsed = time.time() - t_start
    with open(progress_file, "w") as f:
        json.dump(progress, f, indent=2)

    print("\n=== CLINICAL INGESTION COMPLETE ===")
    print(f"Total: {total} | Cached New: {processed} | Already Cached: {skipped} | Failed: {failed}")
    print(f"Total elapsed time: {elapsed / 60.0:.2f} minutes")


if __name__ == "__main__":
    main()
