"""
MCD-rPPG Automated Resumable Downloader (ACM MM 2025 / arXiv:2508.17924).
Streams 3,600 pre-synchronized 100 Hz continuous PPG waveforms,
metadata, and selected multi-view clinical video recordings.
"""

import os
import sys
import json
import time
import argparse
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = ROOT / "data" / "mcd_rppg"
HF_BASE_URL = "https://huggingface.co/datasets/kyegorov/mcd_rppg/resolve/main"
API_URL = "https://huggingface.co/api/datasets/kyegorov/mcd_rppg"


def get_files_list():
    req = urllib.request.Request(API_URL, headers={"User-Agent": "SPC-RRU/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
            siblings = [s["rfilename"] for s in data.get("siblings", [])]
            return siblings
    except Exception as e:
        print(f"[Error] Failed to fetch file list: {e}")
        return []


def download_single_file(rfilename: str, out_dir: Path, max_retries: int = 3) -> bool:
    target_path = out_dir / rfilename
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 100:
        return True

    url = f"{HF_BASE_URL}/{rfilename}"
    part_path = target_path.with_suffix(target_path.suffix + ".part")
    
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SPC-RRU/2.0"})
            with urllib.request.urlopen(req, timeout=25) as resp, open(part_path, "wb") as f:
                f.write(resp.read())
            part_path.replace(target_path)
            return True
        except Exception as e:
            if part_path.exists():
                try: part_path.unlink()
                except Exception: pass
            if attempt < max_retries:
                time.sleep(attempt * 1.5)
            else:
                print(f"[Error] Failed {rfilename} after {max_retries} attempts: {e}")
                return False


def main():
    parser = argparse.ArgumentParser(description="Download MCD-rPPG waveforms and metadata")
    parser.add_argument("--waveforms-only", action="store_true", default=True, help="Download all 3600 continuous 100 Hz PPG arrays")
    parser.add_argument("--download-videos", action="store_true", default=False, help="Also download raw video files")
    parser.add_argument("--max-workers", type=int, default=2, help="Number of concurrent download threads")
    args = parser.parse_args()

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    siblings = get_files_list()
    if not siblings:
        print("No files found or API unreachable.")
        return

    # Always ensure db.csv is downloaded
    if "db.csv" in siblings:
        download_single_file("db.csv", TARGET_DIR)

    to_download = []
    if args.waveforms_only or not args.download_videos:
        to_download.extend([s for s in siblings if s.startswith("ppg_sync_npy/")])
    if args.download_videos:
        to_download.extend([s for s in siblings if s.startswith("video/")])

    print(f"\n==========================================")
    print(f"MCD-rPPG Downloader: {len(to_download)} files queued for download.")
    print(f"Target Directory: {TARGET_DIR}")
    print(f"Threads: {args.max_workers}")
    print(f"==========================================")

    start_time = time.time()
    completed = 0
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(download_single_file, f, TARGET_DIR): f for f in to_download}
        for future in futures:
            if future.result():
                completed += 1
                if completed % 100 == 0 or completed == len(to_download):
                    pct = (completed / len(to_download)) * 100.0
                    print(f"  -> Downloaded {completed}/{len(to_download)} waveforms ({pct:.1f}%)...")

    elapsed = time.time() - start_time
    print(f"\n[SUCCESS] Completed {completed}/{len(to_download)} files in {elapsed:.1f}s!")


if __name__ == "__main__":
    main()
