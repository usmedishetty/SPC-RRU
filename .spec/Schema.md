# Data & Submission Contracts (Schema)
## FaceVitals (`OmniPhysNet v5.3`) — `.mat` and `.csv` Formats

---

## 1. Competition Naming Rules

- **Round Container:** `Round{X}_{Condition}_{Constraint}.mat` (e.g., `Round1_Baseline_None.mat`)
- **Per-Subject CSV:** `Subject{ID}_{SkinTone}_{Condition}_{Parameter}.{ext}` (e.g., `Subject013_Vitiligo_Baseline_HR.csv`)
  - Valid skin-tone tags: `TypeI`..`TypeVI`, `Vitiligo`
  - Valid parameter tags: `HR`, `SpO2`, `BP`, `AllVitals`

---

## 2. Official `.mat` (HDF5 v7.3) Variables (`src/submission/mat_exporter.py`)

`SubmissionMATExporter.export_mat` and `SubmissionMATExporter.validate_mat` enforce six required top-level variables:

| Variable | Type / Shape | Contents |
| :--- | :--- | :--- |
| **`facial_video`** | `uint8 [N, H, W, 3]` | RGB frames matching `target_video.mp4` |
| **`roi_data`** | `int32 [N, K, 4]` | Per-frame tracked ROI bounding boxes `[x, y, w, h]` |
| **`reference_signal`** | `float64 [N, 1]` | Time-aligned ground-truth HR trace (bpm) |
| **`processed_signal`** | `float64 [N, 1]` | Estimated continuous HR signal (NaN-free) |
| **`metrics`** | `struct` | Required: `MAE`, `RMSE`, `Pearson_r`, `BlandAltman_LoA`; optional: `CRLB_Coverage_95`, `Latency_p95_ms` |
| **`params`** | `struct` | Required: `camera_resolution`, `frame_rate`, `illuminance_lux`, `camera_to_subject_distance`, `subject_fitzpatrick_skin_type`, `subject_age`, `constraint_applied` |

---

## 3. Companion Files in `/Round1_Baseline/`

1. **`target_video.mp4`:** H.264/MPEG-4 clip matching the exact frame count and resolution stored in `facial_video`.
2. **`reference_signal.csv`:** Columns `timestamp_s, hr_bpm_ref`.
3. **`processed_output.csv` & `Subject*_HR.csv`:** Columns `timestamp_s, frame_idx, bvp_hat, hr_bpm_hat, hr_std_crlb, sqi, router_mode, snr_db`.
4. **`evm_pulse_amplified_demo.mp4`:** Eulerian video magnification pulse visualization (`src/preprocessing/evm.py`).
5. **`CHECKSUMS.sha256`:** SHA-256 verification manifest inside `results/IEEE_SPC_2027_FemtoSecSazz_Round1_Submission.zip`.
