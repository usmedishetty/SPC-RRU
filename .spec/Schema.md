# Data Models, Competition Schemas & Memory Taxonomy (Schema)
## FaceVitals-SPC v2.0 — `.mat`, `.csv`, Telemetry Frame & OpenViking Contracts

**Project Slug:** `facevitals-spc-v2`  
**Memory URI:** `viking://projects/facevitals-spc-v2/spec/schema`  

---

## 1. Competition File & Folder Naming Grammar

### 1.1 Mandatory Submission Directory Tree
- `/Round1_Baseline/`
- `/Round2_HR_SpO2/`
- `/Round3_Constrained/`
- `/Round4_FullSystem_Clinical/`

### 1.2 File Naming Templates
- **Consolidated Round Archive:** `Round{X}_{Condition}_{Constraint}.mat`
  - Examples: `Round1_Baseline_None.mat`, `Round2_LowLight_C1.mat`, `Round3_Masked_C7.mat`
- **Per-Subject Artifact:** `Subject{ID}_{SkinTone}_{Condition}_{Parameter}.{ext}`
  - Example: `Subject014_TypeV_LowLight_HR.csv`
  - `ID`: 3-digit zero-padded integer (`001`–`999`)
  - `SkinTone`: `TypeI` | `TypeII` | `TypeIII` | `TypeIV` | `TypeV` | `TypeVI` | `Vitiligo`
  - `Condition`: `Controlled` | `Hospital` | `LowLight` | `LowRes` | `LowBW` | `Aging` | `Masked` | `MultiFace`
  - `Parameter`: `HR` | `SpO2` | `BP` | `AllVitals`

---

## 2. Mandatory `.mat` (HDF5 v7.3) Internal Struct Schema

Every `.mat` archive must contain the exact six top-level structs defined by the IEEE SPC 2027 Training Program:

| Top-Level Struct | Field Name | MATLAB / NumPy Type | Shape | Description & Validation Constraint |
| :--- | :--- | :--- | :--- | :--- |
| **`facial_video`** | `frames` | `uint8` | $[H, W, 3, N]$ | Raw RGB frames (or external URI pointer if $>2\text{ GB}$). |
| | `timestamps_s` | `double` | $[N, 1]$ | Monotonic frame capture timestamps in seconds. |
| | `subject_id` | `char` | string | Must identically match companion `target_video.mp4`. |
| **`roi_data`** | `bbox_xywh` | `single` | $[N, 4]$ | Locked target bounding box $(x, y, w, h)$ in pixels. |
| | `zone_polygons` | `single` | $[N, 6, P, 2]$ | 6 anatomical ROI polygons (L/R forehead, glabella, L/R periocular, cheeks). |
| | `occlusion_mask` | `logical` | $[N, 6]$ | `true` = visible skin; `false` = hard-zeroed occluded zone (C7). |
| | `attention_weights` | `single` | $[N, 6]$ | Dynamic ROI attention weights ($\sum_m \tilde{\alpha}_m = 1$ on valid frames). |
| | `track_confidence` | `single` | $[N, 1]$ | Joint Kalman + Re-ID target lock score $\in [0, 1]$. |
| **`reference_signal`** | `timestamps_s` | `double` | $[K, 1]$ | Time-synchronized clinical sensor timestamps ($\ge 100\text{ Hz}$ raw or resampled). |
| | `ppg_ref` | `double` | $[K, 1]$ | Ground-truth contact PPG / ECG waveform. |
| | `hr_bpm` | `double` | $[K, 1]$ | Reference Heart Rate (bpm). |
| | `spo2_pct` | `double` | $[K, 1]$ | Reference clinical pulse oximeter SpO₂ ($\%$, R2+). |
| | `sbp_mmhg` / `dbp_mmhg` | `double` | $[K, 1]$ | Reference calibrated sphygmomanometer SBP & DBP ($\text{mmHg}$, R3). |
| **`processed_signal`** | `timestamps_s` | `double` | $[N, 1]$ | Output estimation timestamps matching video stream. |
| | `bvp_waveform` | `single` | $[N, 1]$ | Reconstructed zero-mean unit-variance BVP $\hat{p}(t)$. |
| | `hr_bpm` / `hr_std_crlb` | `single` | $[N, 1]$ | Estimated HR and CRLB-floored standard deviation ($\text{bpm}$). |
| | `spo2_pct` / `spo2_std_crlb` | `single` | $[N, 1]$ | Estimated SpO₂ and CRLB-floored SD ($\%$, R2+). |
| | `sbp_mmhg` / `dbp_mmhg` | `single` | $[N, 1]$ | Estimated SBP & DBP ($\text{mmHg}$, R3; strictly $\text{SBP} > \text{DBP}$). |
| | `bp_std_crlb` | `single` | $[N, 2]$ | CRLB-floored SD for `[SBP, DBP]`. |
| | `sqi` | `single` | $[N, 1]$ | Composite Signal Quality Index $\in [0, 1]$. |
| | `router_mode` | `uint8` | $[N, 1]$ | `0=DEEP`, `1=BLEND`, `2=FALLBACK`, `3=ABSTAIN`. |
| **`metrics`** | `mae`, `rmse`, `pearson_r` | `struct` | per vital | Scalar validation/test accuracy metrics per active vital. |
| | `bland_altman` | `struct` | per vital | `bias`, `loa_low` ($\text{bias}-1.96\sigma$), `loa_high` ($\text{bias}+1.96\sigma$). |
| | `crlb_coverage_95` | `double` | per vital | Fraction of ground-truth points inside $\hat{y} \pm 1.96\hat{\sigma}$. |
| | `latency_ms` | `struct` | scalar | `p50`, `p95`, `p99` wall-clock ms on target hardware. |
| **`params`** | `resolution_wh`, `fps_effective`, `bitrate_kbps` | `double` | $[1,2] / [1,1]$ | Measured stream resolution, effective FPS, and bitrate. |
| | `illuminance_lux`, `camera_distance_cm` | `double` | $[1,1]$ | Measured/estimated face lux and camera distance. |
| | `ita_deg`, `fitzpatrick_type`, `age_band` | `double / char` | scalar | Computed CIE Lab ITA angle, Fitzpatrick I–VI / Vitiligo, age cohort. |
| | `constraints_applied` | `cell / string` | array | Active constraint tags from `{"C1","C2","C3","C4","C5","C6","C7"}`. |
| | `model_version`, `git_commit_hash`, `seed` | `char / uint32` | scalar | Exact reproducibility and calibration manifest provenance. |

---

## 3. Companion CSV Schemas

### 3.1 `reference_signal.csv`
Columns: `timestamp_s, ppg_ref, hr_bpm_ref, spo2_pct_ref, sbp_mmhg_ref, dbp_mmhg_ref` (unused round columns explicitly empty/NaN).

### 3.2 `processed_output.csv`
Columns: `timestamp_s, frame_idx, bvp_hat, hr_bpm_hat, hr_std_crlb, spo2_pct_hat, spo2_std_crlb, sbp_mmhg_hat, dbp_mmhg_hat, sbp_std_crlb, dbp_std_crlb, sqi, router_mode, fault_code, latency_ms`

### 3.3 `benchmark_comparison.csv` (Round 3 Clinical Validation)
Columns: `subject_id, fitzpatrick_type, age_band, constraint_tag, hr_mae, hr_rmse, hr_r, spo2_mae, spo2_rmse, sbp_mae, sbp_sd, dbp_mae, dbp_sd, crlb_cov_95, fallback_pct, abstain_pct, rpi5_latency_p95_ms`

---

## 4. Real-Time Edge Streaming Telemetry Schema (JSON-RPC 2.0 / IPC)

Emitted per update tick over local Unix socket / WebSocket from the C++/ONNX inference daemon to the Live Console UI:
- `jsonrpc`: `"2.0"`
- `method`: `"facevitals.telemetry.frame"`
- `params`:
  - `session_id` (UUIDv4), `frame_idx` (uint64), `timestamp_s` (float64), `delta_t_s` (float32)
  - `tracker`: `{ locked: bool, subject_id: string, bbox_xywh: [4], bystanders_rejected: int, c_trk: float }`
  - `photometry`: `{ lux_est: float, lc_msr_active: bool, ita_deg: float, fitzpatrick: string, sigma_ita: float }`
  - `rois`: `{ visibility: [6], attention: [6], c7_mask_active: bool }`
  - `vitals`: `{ bvp_sample: float, hr: { val, std_crlb }, spo2: { val, std_crlb }, sbp: { val, std_crlb }, dbp: { val, std_crlb } }`
  - `router`: `{ mode: "DEEP"|"BLEND"|"FALLBACK"|"ABSTAIN", sqi: float, fault_code: string|null }`
  - `edge_perf`: `{ frame_ms: float, p95_ms: float, fps_eff: float, ram_mb: float }`

---

## 5. OpenViking Persistent Memory URI Taxonomy

| Memory URI | Stored Artifact / Checkpoint Payload |
| :--- | :--- |
| `viking://projects/facevitals-spc-v2/spec/*` | Canonical 8-file SDD specifications (`prd`, `techspec`, `architecture`, `appflow`, `design`, `rules`, `schema`, `tracker`). |
| `viking://projects/facevitals-spc-v2/calibration/thresholds` | Validation-calibrated $\tau_{\text{high}}, \tau_{\text{low}}, \tau_{\text{id}}, \tau_{\text{vis}}$ with SHA-256 hash. |
| `viking://projects/facevitals-spc-v2/experiments/ablations` | Logged results for Ablations A1–A8 across participant-disjoint GroupKFold splits. |
| `viking://projects/facevitals-spc-v2/pil/rpi5_equivalence` | SIL/PIL numerical parity logs and RPi 5 latency histograms. |
| `viking://projects/facevitals-spc-v2/submissions/round_{1,2,3}` | Final verified `.mat` manifest hashes and submission audit receipts. |

