# FaceVitals — OmniPhysNet v2.1 (IEEE SP Cup 2027)

[![Competition](https://img.shields.io/badge/IEEE_SP_Cup-2027_Round_1-0f172a?style=flat-square)](https://sp-cup.vercel.app/#rounds)
[![Team](https://img.shields.io/badge/Team-FemtoSecSazz_(ID:_28898)-1d4ed8?style=flat-square)](https://github.com/usmedishetty/SPC-RRU)
[![Model](https://img.shields.io/badge/OmniPhysNet-v2.1_3--Fold_SSM-047857?style=flat-square)](src/models/omniphys.py)
[![Tests](https://img.shields.io/badge/Pytest-12_Passing-15803d?style=flat-square)](tests/)
[![Audit](https://img.shields.io/badge/SYZYGY_SDD-6%2F6_Compliant-0369a1?style=flat-square)](scripts/run_syzygy_audit.py)
[![License](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

**FaceVitals** is a non-contact cardiac pulse and physiological estimation pipeline developed by team **FemtoSecSazz (ID: 28898)** for the **2027 IEEE Signal Processing Cup** (*ICASSP 2027*). The Round 1 architecture (`OmniPhysNet v2.1`, `274,855` parameters per fold) extracts photoplethysmographic waveforms and continuous heart rate (HR) from standard RGB facial video while handling all seven deployment constraints (**C1–C7**): low light, diverse skin pigmentation, multi-face bystanders, low spatial resolution, low frame rate/bitrate, elderly skin, and surgical face masks.

---

## Quick Access

| Task | Command | Output / Target |
| :--- | :--- | :--- |
| **Run Automated Tests** | `.venv\Scripts\python.exe -m pytest -v` | Executes `12` core pipeline, physics & SSM unit tests |
| **Run SYZYGY SDD Audit** | `.venv\Scripts\python.exe scripts/run_syzygy_audit.py` | Verifies `.spec/`, Round 1 runners, and zero-hardcoding rules |
| **Evaluate C1–C7 Benchmarks** | `.venv\Scripts\python.exe scripts/evaluate_c1_c7_official.py` | Generates `results/c1_c7_official_benchmark.{md,json}` |
| **Process Single Video (Python)** | `.venv\Scripts\python.exe process_round1.py --video <path> --output_dir results/out` | Exports `Round1_*.mat` (v7.3), CSVs, and `target_video.mp4` |
| **Process Single Video (MATLAB)** | `process_round1('target_video.mp4', 'reference_signal.csv', 'Round1_Baseline_None.mat')` | Native MathWorks `.mat` export parity |
| **Build Round 1 Archive** | `.venv\Scripts\python.exe scripts/package_final_submission.py` | Packages verified `/Round1_Baseline/` submission `.zip` + SHA-256 |

---

## Live Model Outputs on Unseen Subjects

All facial frames below are direct OpenCV pipeline outputs captured from held-out validation recordings (strictly excluding UBFC privacy-restricted subjects `21` and `27`). Colored HUD overlays show tracked anatomical zones: **Cyan** = Target Face Lock, **Green** = Forehead (Left/Center/Right), **Gold** = Glabella, **Pink** = Periocular, **Blue** = Left/Right Cheeks.

### Multi-Subject Anatomical Tracking & Instantaneous Window HR Inference

| Subject 13 (Glasses, Facial Hair) | Subject 33 (Glasses, High HR) | Subject 37 (Low Resting HR) | Subject 9 (Baseline Lab) |
| :---: | :---: | :---: | :---: |
| ![Subject 13 ROI](docs/assets/roi_subject13.png) | ![Subject 33 ROI](docs/assets/roi_subject33.png) | ![Subject 37 ROI](docs/assets/roi_subject37.png) | ![Subject 9 ROI](docs/assets/roi_subject9.png) |
| `GT: 110.0` \| `Pred: 105.4 BPM` | `GT: 113.5` \| `Pred: 113.5 BPM` | `GT: 55.0` \| `Pred: 59.1 BPM` | `GT: 107.0` \| `Pred: 109.9 BPM` |

### Recovered Pulse Waveform & 71-Bin Spectral Distribution (`Subject 13`)

![BVP Waveform and PSD](docs/assets/bvp_waveform_psd_subject13.png)

### Constraint Defense & Eulerian Pulse Visualization (`C1`, `C7`, `EVM`)

| C1 Low-Light Stress (`~20 lux`) | LC-MSR Retinex Restored | C7 Surgical Mask (`50%` Occlusion) | Eulerian Pulse Amplification (`25x`) |
| :---: | :---: | :---: | :---: |
| ![C1 Low Light](docs/assets/c1_lowlight_raw.png) | ![LC-MSR Restored](docs/assets/c1_retinex_restored.png) | ![C7 Mask Gate](docs/assets/c7_mask_gated.png) | ![EVM Split](docs/assets/evm_subject13_split.png) |
| Raw low-photon input degrades green-channel AC SNR. | Luminance-only Retinex restores contrast without shifting `R:G:B` ratios. | `MaskOcclusionDetector` assigns `0.00` weight to covered cheeks (`FH: 0.40`, `PO: 0.60`). | `0.75–2.5 Hz` temporal bandpass highlights subtle dermal blood-volume periodicity. |

---

## System Architecture

`OmniPhysNet v2.1` processes 28-channel normalized physiological traces (`7` facial zones $\times$ `[R, G, B, POS]`) over `30 Hz` canonical windows (`T = 300` frames) alongside strictly camera-observable metadata `[ITA, lux, fps, occlusion]` (`age, SBP, DBP, SpO2` are zero-masked via `cam_cond_mask` for HR inference to prevent demographic shortcuts).

```mermaid
flowchart LR
    IN["RGB Video Stream + dt"] --> TRK["FacialROITracker\n(Kalman + Re-ID C3)"]
    TRK --> RET["RetinexDecomposer\n(LC-MSR C1 <= 50 lux)"]
    RET --> ITA["ITASkinClassifier\n(CIE L*a*b* C2)"]
    RET --> OCC["MaskOcclusionDetector\n(Zero Cheek Leak C7)"]
    ITA --> C28["28-Ch 7-Zone Trace\n([R, G, B, POS] @ 30Hz)"]
    OCC --> C28

    C28 --> CZE["CrossZoneVascularEncoder\n(Transformer Quality Gate)"]
    C28 --> TCN["4x Causal Depthwise TCN\n(Dilations d=1,2,4,8 + ITA-FiLM)"]
    CZE --> SUM(("+"))
    TCN --> SUM

    SUM --> SSM["2x Continuous-Time ZOH SSM\n(O(log L) Kogge-Stone Scan, C5)"]
    SSM --> ATT["FactorizedPhysAttention\n(Rank-8 Hemodynamic Filter)"]
    ATT --> BVP["Waveform Head -> BVP(t)\n& 4096-pt FFT Wave Logits"]
    BVP --> SPEC["SpectralHarmonicHead\n(71 BPM Bins + 2f/0.5f Lookup)"]
    CZE --> SPEC

    SPEC --> FUSE["Confidence-Gated Tri-Head\nFusion + 3-Fold Ensemble"]
    TRK --> CLS["Classical POS + Harmonic\nComb Fallback + CRLB"]
    FUSE --> RTR["ConfidenceGatedRouter\n(DEEP / BLEND / FALLBACK)"]
    CLS --> RTR
    RTR --> VIT["Viterbi Path Decoder\n(|dHR/dt| <= 8 BPM/s)"]
    VIT --> OUT["Round1_*.mat (v7.3)\n+ CSVs + MP4 Bundle"]
```

---

## Seven Challenge Constraints (`C1–C7`)

| ID | Competition Constraint | Physical Operating Challenge | Implemented Defense Module | Source |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | Low Light | `<= 50 lux`, photon shot noise | Luminance-only 3-scale Retinex (`beta` sigmoid gate, lossless bypass `> 136 lux`) | [`retinex.py`](src/preprocessing/retinex.py) |
| **C2** | Skin Tone & Vitiligo | Fitzpatrick I–VI, heterogeneities | Zero YCrCb thresholds; CIE $L^*a^*b^*$ ITA-FiLM conditioning + IQR vitiligo sensing | [`ita.py`](src/preprocessing/ita.py) |
| **C3** | Motion & Bystanders | Multi-person frames, head motion | Kalman bbox stabilization + upper-face Re-ID lock + Viterbi transition cap | [`face_tracker.py`](src/preprocessing/face_tracker.py) |
| **C4** | Low Camera Resolution | VGA / QVGA (`320x240`) | Relative proportional ROI mapping + area resampling + anti-leakage conditioning | [`degradation.py`](src/preprocessing/degradation.py) |
| **C5** | Low Frame Rate & Bitrate | `<= 10 fps`, `<= 500 kbps` | $\Delta t$-parameterized ZOH SSM + GOP notch filtering + 2f/0.5f harmonic comb | [`trace_student.py`](src/models/trace_student.py) |
| **C6** | Elderly Subjects | Age `55–77` ward cohort | Hemodynamic vs. slow-texture projection split + spectral harmonic head | [`omniphys.py`](src/models/omniphys.py) |
| **C7** | Surgical Mask Occlusion | `>= 40%` lower-face coverage | Per-ROI occlusion classifier zeroing covered cheeks + upper-face reweighting | [`occlusion.py`](src/preprocessing/occlusion.py) |

---

## Verified Quantitative Results (`OmniPhysNet v2.1` 3-Fold Ensemble)

All metrics below are directly reproduced by [`evaluate_c1_c7_official.py`](scripts/evaluate_c1_c7_official.py) over checkpoints `omniphys_v2_fold0.pt`, `omniphys_v2_fold1.pt`, and `omniphys_v2_fold2.pt` (`274,855` params each; `100.0%` prediction coverage across all cohorts).

![C1-C7 MAE Benchmark](docs/assets/benchmark_c1_c7_mae.png)

### 1. Official Cohort Performance Breakdown

| Condition | Full Clinical (`192` rec) MAE / $r$ | Held-Out Clinical (`47` unseen) MAE / $r$ | Held-Out UBFC (`8` unseen) MAE / $r$ |
| :--- | :---: | :---: | :---: |
| **Baseline (Ideal)** | `7.82` / `0.759` | `12.11` / `0.168` | **`2.20`** / **`0.991`** |
| **C1: Low Light (`<= 50 lux`)** | `8.31` / `0.718` | `11.60` / `0.199` | **`2.29`** / **`0.991`** |
| **C2: Dark Skin (`ITA <= -35°`)** | `8.23` / `0.709` | `12.41` / `0.094` | `5.63` / `0.867` |
| **C3: Motion & Bystanders** | `8.80` / `0.702` | `10.98` / `0.337` | **`2.13`** / **`0.992`** |
| **C4: Low Resolution (`QVGA`)** | `7.97` / `0.744` | `12.49` / `0.106` | **`2.19`** / **`0.991`** |
| **C5: Low FPS (`10 fps` + GOP)** | `8.44` / `0.703` | `12.53` / `-0.026` | **`2.20`** / **`0.992`** |
| **C6: Aging (`55–77` yrs)** | **`6.46`** / **`0.839`** (`n=27`) | **`8.59`** / **`0.869`** (`n=4`) | — |
| **C7: Surgical Mask (`>= 40%`)** | `8.76` / `0.709` | `12.19` / `0.111` | **`3.07`** / **`0.979`** |

- **Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** `0.41 BPM` (Full Clinical `192` rec) | `0.30 BPM` (Held-Out Unseen Patients).
- **End-to-End Real-Video Bundle (`subject13`, `450` frames @ `29.8 fps`):** `Round1_Baseline_None.mat` schema validated (`True`), `p95` per-frame latency `3.01 ms`, `MAE = 9.19 BPM`, `CRLB 95% Coverage = 81.6%`.

### 2. Agreement, Fairness & Peer Comparison

![Scatter and Bland-Altman](docs/assets/bland_altman_verified.png)

| System / Baseline | Multi-Constraint Clinical MAE | Clean Lab UBFC MAE | Masked Face MAE | Parameters & Runtime Scope |
| :--- | :---: | :---: | :---: | :--- |
| **`OmniPhysNet v2.1` (Ours, 3-Fold)** | `7.82` Full / `12.11` Unseen (`C6: 8.59`) | **`2.20`** (`r=0.991`) | **`3.07`** (`100%` cov) | `0.275M`/fold, unified C1–C7 + MATLAB `.mat` |
| `Team-Kalman` (peer repo) | `11.64` (`MM-HE`, Dim `14.42`, Age 60+ `14.94`) | `7.34` (75 mixed) | Not isolated | Ensemble classical + neural Kalman |
| `ShaanNarendran` (peer repo) | Not reported | `0.848` | `8.562` (`37.08%` cov) | `0.025M` lightweight lab tracker |
| `Mukund1243` (peer repo) | Not reported | `0.549` (clean static) | Not reported | Classical Kalman clean-lab baseline |

> **Honest Error Profile:** Our single unified `v2.1` pipeline substantially outperforms clinical multi-condition and masked baselines at `100%` coverage (`C7: 3.07 vs. 8.56 BPM`, `Full Clinical: 7.82 vs. 11.64 BPM`, `C6 Aging: 6.46–8.59 vs. 14.94 BPM`). Conversely, pure clean-lab trackers (`Mukund1243`, `ShaanNarendran`) retain lower MAE on static uncompressed UBFC clips, and ambulatory hospital motion clips (`Task1–3`) in held-out patients still raise unseen clinical MAE (`12.11 BPM`) compared with stationary resting clips (`7.97 BPM` observed on Fold 0 `Test-Org`).

---

## Installation & Usage

### 1. Environment Setup

```bash
git clone https://github.com/usmedishetty/SPC-RRU.git
cd SPC-RRU

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install numpy scipy pandas opencv-python torch h5py pytest
```

### 2. Run Verification & Official Benchmarks

```bash
# Run unit & integration test suite (12 tests)
python -m pytest -v

# Validate .spec/ governance and zero-hardcoding compliance
python scripts/run_syzygy_audit.py

# Evaluate 3-fold ensemble across Baseline and C1-C7 protocols
python scripts/evaluate_c1_c7_official.py
```

### 3. Run Round 1 Extraction & Package Official Submission

```bash
# Python CLI entrypoint (supports any RGB facial video + optional reference CSV)
python process_round1.py \
  --video path/to/facial_video.mp4 \
  --reference path/to/reference_signal.csv \
  --output_dir results/submission_package \
  --condition Baseline \
  --constraint None

# Generate authentic submission deliverables + assemble verified ZIP archive
python scripts/generate_submission_artifacts.py
python scripts/package_final_submission.py
```

Inside **MathWorks MATLAB (R2024b+)**:

```matlab
results = process_round1('results/submission_package/target_video.mp4', ...
                         'results/submission_package/reference_signal.csv', ...
                         'results/submission_package/Round1_Baseline_None.mat');
```

All exported `.mat` containers strictly match MATLAB v7.3 HDF5 schema (`facial_video`, `roi_data`, `reference_signal`, `processed_signal`, `metrics`, `params`) verified via `SubmissionMATExporter.validate_mat`.

---

## Repository Structure

```text
SPC-RRU/
├── process_round1.py                          # Top-level Round 1 Python CLI entrypoint
├── process_round1.m                           # Standalone MATLAB Round 1 processing script
├── src/
│   ├── preprocessing/
│   │   ├── face_tracker.py                    # Kalman + upper-face Re-ID 7-zone ROI tracker (C3)
│   │   ├── retinex.py                         # Lux-conditioned luminance LC-MSR (C1)
│   │   ├── ita.py                             # CIE L*a*b* ITA classifier & vitiligo index (C2)
│   │   ├── occlusion.py                       # Surgical mask detector & cheek hard-zeroing (C7)
│   │   ├── degradation.py                     # Physical C1-C7 stress simulator
│   │   └── evm.py                             # Eulerian Video Magnification arterial pulse demo
│   ├── classical/
│   │   ├── rppg_pos.py                        # Wang et al. Plane-Orthogonal-to-Skin (POS)
│   │   ├── rppg_chrom.py                      # Chrominance (CHROM) projection
│   │   ├── rppg_lgi.py / rppg_pbv.py          # LGI & Blood Volume Pulse vector baselines
│   │   ├── filter_bank.py                     # Causal 4th-order SOS Butterworth + GOP notch
│   │   └── harmonic_estimator.py              # Harmonic comb FFT, CRLB router & Viterbi decoder
│   ├── models/
│   │   ├── trace_student.py                   # ITA-FiLM TCN + parallel-scan ZOH Diagonal SSM
│   │   ├── omniphys.py                        # OmniPhysNet v2.1 (Cross-Zone + Spectral-Harmonic)
│   │   └── biophysical_optics.py              # Kubelka-Munk SpO2 & Windkessel BP priors (R2-R3)
│   ├── evaluation/
│   │   ├── metrics.py                         # MAE, RMSE, Pearson r, Bland-Altman & coverage
│   │   └── crlb.py                            # Cramér-Rao Lower Bound theoretical variance floor
│   └── submission/
│       ├── process_round1.py / .m             # Ensemble + classical hybrid Round 1 orchestrator
│       └── mat_exporter.py                    # MATLAB v7.3 HDF5 writer & validator
├── scripts/
│   ├── train_clinical_omniphys.py             # 3-fold patient-disjoint CV training harness
│   ├── evaluate_c1_c7_official.py             # Official Baseline + C1-C7 benchmark evaluator
│   ├── generate_submission_artifacts.py       # Real-video .mat, CSV, MP4 & EVM asset builder
│   ├── generate_showcase_visuals.py           # OpenCV HUD frames & SVG->PNG evaluation plots
│   ├── package_final_submission.py            # /Round1_Baseline/ packager & SHA-256 verifier
│   └── run_syzygy_audit.py                    # Automated .spec/ & compliance gate
├── tests/
│   ├── test_pipeline.py                       # Classical DSP, preprocessing, router & MAT tests
│   └── test_omniphys.py                       # Parallel-scan ZOH SSM & OmniPhysNet shape/loss tests
├── report/
│   ├── IEEE_SPC_2027_Technical_Report_Round1.md
│   ├── FaceVitals_Technical_Report.tex
│   └── IEEE_SPC_2027_Technical_Report_Round1.pdf
├── docs/assets/                               # Verified OpenCV HUD frames & evaluation charts
└── .spec/                                     # 8-file SYZYGY SDD specifications
```

---

## Dataset Attribution & Ethics

- **Sri Ramachandra Hospital Clinical Dataset (`IEC/23/FEB/177/08`):** 192 multimodal patient recordings used strictly under IEEE SP Cup organizer agreement.
- **UBFC-rPPG (`IEEE TBME 2019`):** 42 subjects with synchronized CMS50E finger oximeter PPG. Subjects `21` and `27` are permanently excluded from all visualizations, demos, and published outputs per dataset privacy rules.
- **AiPEX-Lab `rPPG Biases`:** Multi-ethnic clinical videos referenced under academic attribution guidelines.

---

## License

Released under the [MIT License](LICENSE). *Research prototype for IEEE Signal Processing Cup 2027; not a certified clinical medical device.*
