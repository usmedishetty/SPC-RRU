"""
Official UBFC-rPPG Multi-Source Resumable Downloader.
Downloads full uncompressed raw videos (vid.avi) and ground truth (ground_truth.txt)
from the HuggingFace UBFC mirror with:
- HTTP Range-based resume (zero wasted bandwidth on interruptions)
- Atomic file renaming (.part -> final file)
- Retry with exponential backoff
- Live progress telemetry and JSON status tracking
"""

import os
import sys
import time
import json
import argparse
import urllib.request
from pathlib import Path

# UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = ROOT / "data" / "ubfc_rppg" / "raw_subjects"
HF_BASE_URL = "https://huggingface.co/datasets/thachha901/UBFC/resolve/main/UBFC"
API_URL = "https://huggingface.co/api/datasets/thachha901/UBFC"


def get_all_subjects():
    req = urllib.request.Request(API_URL, headers={"User-Agent": "SPC-RRU-Downloader/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
            siblings = [s["rfilename"] for s in data.get("siblings", [])]
            subjects = set()
            for s in siblings:
                parts = s.split("/")
                if len(parts) >= 2 and parts[0] == "UBFC" and parts[1].startswith("subject"):
                    subjects.add(parts[1])
            # Natural sort (subject1, subject2, ... subject49)
            return sorted(list(subjects), key=lambda x: int(x.replace("subject", "")))
    except Exception as e:
        print(f"[Warning] Failed to fetch subject list from API ({e}), falling back to default list.")
        return [f"subject{i}" for i in range(1, 50)]


def download_file_resumable(url: str, target_path: Path, max_retries: int = 5) -> bool:
    part_path = target_path.with_suffix(target_path.suffix + ".part")
    
    # 1. Get remote file size
    head_req = urllib.request.Request(url, headers={"User-Agent": "SPC-RRU-Downloader/2.0"}, method="HEAD")
    try:
        with urllib.request.urlopen(head_req, timeout=15) as resp:
            total_size = int(resp.headers.get("Content-Length", 0))
    except Exception as e:
        print(f"  [Error] HEAD request failed: {e}")
        total_size = 0

    # If target already exists and size matches, skip
    if target_path.exists():
        cur_size = target_path.stat().st_size
        if total_size > 0 and cur_size == total_size:
            print(f"  [OK] Already complete: {target_path.name} ({cur_size / 1024 / 1024:.1f} MB)")
            return True
        elif total_size == 0 and cur_size > 1000:
            print(f"  [OK] Exists (unverified size): {target_path.name} ({cur_size / 1024 / 1024:.1f} MB)")
            return True

    for attempt in range(1, max_retries + 1):
        try:
            start_byte = part_path.stat().st_size if part_path.exists() else 0
            if total_size > 0 and start_byte >= total_size:
                part_path.replace(target_path)
                print(f"  [OK] Completed from cache: {target_path.name} ({total_size / 1024 / 1024:.1f} MB)")
                return True

            headers = {"User-Agent": "SPC-RRU-Downloader/2.0"}
            if start_byte > 0:
                headers["Range"] = f"bytes={start_byte}-"
                print(f"  [Resume] Resuming {target_path.name} from {start_byte / 1024 / 1024:.1f} MB / {total_size / 1024 / 1024:.1f} MB...")
            else:
                print(f"  [Start] Downloading {target_path.name} ({total_size / 1024 / 1024:.1f} MB)...")

            req = urllib.request.Request(url, headers=headers)
            chunk_size = 1024 * 1024  # 1 MB chunks
            last_report = time.time()
            bytes_downloaded = start_byte

            with urllib.request.urlopen(req, timeout=30) as resp, open(part_path, "ab" if start_byte > 0 else "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    bytes_downloaded += len(chunk)
                    now = time.time()
                    if now - last_report >= 3.0:
                        pct = (bytes_downloaded / total_size * 100.0) if total_size > 0 else 0.0
                        mb = bytes_downloaded / 1024 / 1024
                        total_mb = total_size / 1024 / 1024
                        print(f"    -> {mb:.1f} MB / {total_mb:.1f} MB ({pct:.1f}%)")
                        last_report = now

            # Verify size if known
            final_size = part_path.stat().st_size
            if total_size > 0 and final_size != total_size:
                raise IOError(f"Size mismatch: downloaded {final_size} bytes, expected {total_size} bytes")

            part_path.replace(target_path)
            print(f"  [Success] Saved {target_path.name} ({final_size / 1024 / 1024:.1f} MB)!")
            return True

        except Exception as e:
            print(f"  [Retry {attempt}/{max_retries}] Error downloading {target_path.name}: {e}")
            if attempt < max_retries:
                backoff = attempt * 2
                print(f"  Waiting {backoff}s before retrying...")
                time.sleep(backoff)
            else:
                print(f"  [FAILED] All {max_retries} attempts failed for {target_path.name}")
                return False


def download_subject(subject_id: str, out_dir: Path) -> dict:
    subj_dir = out_dir / subject_id
    subj_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n==========================================")
    print(f"Processing Raw Subject: {subject_id}")
    print(f"==========================================")

    results = {}
    files = ["ground_truth.txt", "vid.avi"]
    for fname in files:
        url = f"{HF_BASE_URL}/{subject_id}/{fname}"
        target = subj_dir / fname
        ok = download_file_resumable(url, target)
        results[fname] = ok

    return {
        "subject": subject_id,
        "success": all(results.values()),
        "files": results
    }


def update_status(status_file: Path, subject_id: str, status: dict):
    data = {}
    if status_file.exists():
        try:
            with open(status_file, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}
    data[subject_id] = status
    with open(status_file, "w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Download raw uncompressed UBFC-rPPG subjects")
    parser.add_argument("--subjects", nargs="+", default=["all"], help="Subjects to download ('all' or specific IDs like subject1 subject2)")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of subjects to download")
    args = parser.parse_args()

    out_dir = TARGET_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    status_file = out_dir / "status.json"

    if "all" in args.subjects:
        all_subjs = get_all_subjects()
        print(f"Found {len(all_subjs)} total subjects on Hugging Face UBFC mirror.")
    else:
        all_subjs = args.subjects

    if args.limit:
        all_subjs = all_subjs[:args.limit]
        print(f"Limiting to first {args.limit} subjects.")

    completed = 0
    total = len(all_subjs)
    start_time = time.time()

    for idx, subj in enumerate(all_subjs, 1):
        print(f"\n[{idx}/{total}] Starting {subj}...")
        res = download_subject(subj, out_dir)
        update_status(status_file, subj, res)
        if res["success"]:
            completed += 1

    elapsed = time.time() - start_time
    print(f"\n==========================================")
    print(f"DOWNLOAD COMPLETE: {completed}/{total} subjects successfully downloaded in {elapsed / 60:.1f} minutes.")
    print(f"Target directory: {out_dir}")
    print(f"==========================================")


if __name__ == "__main__":
    main()
