"""
Official IEEE Signal Processing Cup 2027 - Phase 1 Final Submission Packaging Script.
Team: FemtoSecSazz (Team ID: 28898)
Challenge: FaceVitals: Contactless, Bias-Robust Estimation of Heart Rate from RGB Facial Videos

Assembles, verifies, and packages official deliverables with /Round1_Baseline/ hierarchy into:
results/IEEE_SPC_2027_FemtoSecSazz_Round1_Submission.zip
"""

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.submission.mat_exporter import SubmissionMATExporter


def sha256_file(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def package_final_submission():
    print("=================================================================")
    print("ASSEMBLING OFFICIAL IEEE SP CUP 2027 PHASE 1 SUBMISSION PACKAGE")
    print("Team ID: 28898 | Team Name: FemtoSecSazz")
    print("=================================================================")

    sub_pkg_dir = ROOT / "results" / "submission_package"
    report_dir = ROOT / "report"
    results_dir = ROOT / "results"
    bench_json = results_dir / "c1_c7_official_benchmark.json"

    if not sub_pkg_dir.exists():
        raise FileNotFoundError(f"Missing submission directory: {sub_pkg_dir}")

    subj_csvs = sorted(sub_pkg_dir.glob("Subject*.csv"))
    subj_csv_path = subj_csvs[0] if subj_csvs else (sub_pkg_dir / "processed_output.csv")

    round1_files = {
        "Round1_Baseline/Round1_Baseline_None.mat": sub_pkg_dir / "Round1_Baseline_None.mat",
        f"Round1_Baseline/{subj_csv_path.name}": subj_csv_path,
        "Round1_Baseline/reference_signal.csv": sub_pkg_dir / "reference_signal.csv",
        "Round1_Baseline/processed_output.csv": sub_pkg_dir / "processed_output.csv",
        "Round1_Baseline/evm_pulse_amplified_demo.mp4": sub_pkg_dir / "evm_pulse_amplified_demo.mp4",
        "Round1_Baseline/target_video.mp4": sub_pkg_dir / "target_video.mp4",
    }

    root_files = {
        "process_round1.py": ROOT / "process_round1.py",
        "process_round1.m": ROOT / "process_round1.m",
        "IEEE_SPC_2027_Technical_Report_Round1.md": report_dir / "IEEE_SPC_2027_Technical_Report_Round1.md",
        "FaceVitals_Technical_Report.tex": report_dir / "FaceVitals_Technical_Report.tex",
        "c1_c7_official_benchmark.json": bench_json,
        "c1_c7_official_benchmark.md": results_dir / "c1_c7_official_benchmark.md",
    }
    pdf_report = report_dir / "IEEE_SPC_2027_Technical_Report_Round1.pdf"
    if pdf_report.exists():
        root_files["IEEE_SPC_2027_Technical_Report_Round1.pdf"] = pdf_report

    all_files = {**round1_files, **root_files}

    print("\n[Step 1/5] Verifying required deliverable files...")
    for arcname, p in all_files.items():
        if not p.exists():
            raise FileNotFoundError(f"CRITICAL: Missing deliverable {arcname} at {p}")
        print(f"  [OK] {arcname:54s} ({p.stat().st_size / 1024:8.1f} KB)")

    print("\n[Step 2/5] Validating MATLAB .mat container schema...")
    val_res = SubmissionMATExporter.validate_mat(str(round1_files["Round1_Baseline/Round1_Baseline_None.mat"]))
    if not val_res.get("valid", False):
        raise ValueError(f"MATLAB schema validation failed: {val_res}")
    print("  [OK] MATLAB container schema verified: all required top-level groups present.")

    staging_dir = results_dir / "staging_submission"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    for arcname, src in all_files.items():
        dest = staging_dir / arcname
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

    # Read actual observed metrics dynamically so SUBMISSION_README never drifts from benchmark
    metrics_rows = ""
    ver_label = "v4.1"
    if bench_json.exists():
        bdata = json.loads(bench_json.read_text(encoding="utf-8"))
        ver_label = bdata.get("version", ver_label)
        full_c = bdata.get("full_cohort", {})
        held_c = bdata.get("heldout_disjoint", {})
        for cid, row in full_c.items():
            hrow = held_c.get(cid, {})
            h_mae = f"{hrow['mae_bpm']:.2f}" if "mae_bpm" in hrow else "-"
            metrics_rows += (
                f"| {row['name']} | {row['mae_bpm']:.2f} | {h_mae} | {row['pearson_r']:.3f} | {row['coverage_pct']:.1f}% |\n"
            )

    readme_content = f"""# IEEE Signal Processing Cup 2027 — Round 1 Submission Package
- **Team ID:** `28898` (`FemtoSecSazz`)
- **Track:** FaceVitals: Contactless, Bias-Robust Heart Rate Estimation from RGB Video
- **Phase:** Round 1 (Heart Rate across C1–C7 Constraints)
- **Repository:** https://github.com/usmedishetty/SPC-RRU

## Directory Layout
- `Round1_Baseline/Round1_Baseline_None.mat`: Official MAT container (`facial_video`, `roi_data`, `reference_signal`, `processed_signal`, `metrics`, `params`) generated from held-out real camera inference.
- `Round1_Baseline/target_video.mp4`, `reference_signal.csv`, `processed_output.csv`, `{subj_csv_path.name}`, `evm_pulse_amplified_demo.mp4`
- `process_round1.py` & `process_round1.m`: End-to-end Round 1 runners.
- `IEEE_SPC_2027_Technical_Report_Round1.md` / `.pdf` / `FaceVitals_Technical_Report.tex`: Final Round 1 Technical Report.

## Verified Clinical Benchmark Summary (OmniPhysNet {ver_label})
| Condition | Full Clinical MAE (BPM) | Held-Out Unseen Patient MAE (BPM) | Pearson r (Full) | Coverage |
| :--- | :---: | :---: | :---: | :---: |
{metrics_rows}"""
    (staging_dir / "SUBMISSION_README.md").write_text(readme_content, encoding="utf-8")

    checksum_lines = []
    for filepath in sorted(staging_dir.rglob("*")):
        if filepath.is_file() and filepath.name != "CHECKSUMS.sha256":
            rel = filepath.relative_to(staging_dir).as_posix()
            checksum_lines.append(f"{sha256_file(filepath)}  {rel}")
    (staging_dir / "CHECKSUMS.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    zip_path = results_dir / "IEEE_SPC_2027_FemtoSecSazz_Round1_Submission.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for filepath in sorted(staging_dir.rglob("*")):
            if filepath.is_file():
                zipf.write(filepath, arcname=filepath.relative_to(staging_dir).as_posix())

    with zipfile.ZipFile(zip_path, "r") as zipf:
        bad_file = zipf.testzip()
        if bad_file:
            raise RuntimeError(f"Corrupted file inside zip: {bad_file}")
        namelist = zipf.namelist()

    shutil.rmtree(staging_dir)
    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nVerified archive created: {zip_path} ({zip_size_mb:.2f} MB, {len(namelist)} files)")
    return str(zip_path)


if __name__ == "__main__":
    package_final_submission()
