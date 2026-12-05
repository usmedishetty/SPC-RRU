# FaceVitals — OmniPhysNet v5.3 (IEEE SP Cup 2027)

[![Competition](https://img.shields.io/badge/IEEE_SP_Cup-2027_Round_1-0f172a?style=flat-square)](https://sp-cup.vercel.app/#rounds)
[![Team](https://img.shields.io/badge/Team-FemtoSecSazz_(ID:_28898)-1d4ed8?style=flat-square)](https://github.com/usmedishetty/SPC-RRU)
[![Model](https://img.shields.io/badge/OmniPhysNet-v5.3_30--Fold_SSM-047857?style=flat-square)](src/models/omniphys.py)
[![Tests](https://img.shields.io/badge/Pytest-14_Passing-15803d?style=flat-square)](tests/)
[![License](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

We built **FaceVitals (`OmniPhysNet v5.3`)**, a non-contact cardiac pulse and heart rate estimation system, as **Team FemtoSecSazz (ID: 28898)** for the **2027 IEEE Signal Processing Cup** (*ICASSP 2027*). For Round 1, we trained a 30-fold cross-generation ensemble (`v3.1`, `v3.3`, `v4.0`, `v5.0`, `v5.1`, and `v5.2`, `292,379` parameters per fold) on `1,983` clinical and laboratory recordings to extract photoplethysmographic (BVP) waveforms and continuous heart rate (HR) across all seven challenge constraints (**C1–C7**): low light, skin tone diversity, multi-face bystanders, low spatial resolution, low frame rate/bitrate, aging skin, and lower-face surgical masks.

---

## Quick Access

We provide entrypoints to run our automated unit checks, reproduce our four-cohort evaluation, process videos in Python or MATLAB, and assemble our Round 1 submission archive:

| Task | Command | Output / Target |
| :--- | :--- | :--- |
| **Run Our Test Suite** | `.venv\Scripts\python.exe -m pytest -v` | Runs our `14` unit and integration checks |
| **Reproduce C1–C7 Benchmarks** | `.venv\Scripts\python.exe scripts/evaluate_c1_c7_official.py` | Evaluates 4 cohorts -> `results/c1_c7_official_benchmark.{md,json}` |
| **Process Single Video (Python)** | `.venv\Scripts\python.exe process_round1.py --video <path> --output_dir results/out` | Exports `Round1_*.mat` (v7.3), CSVs, and `target_video.mp4` |
| **Process Single Video (MATLAB)** | `process_round1('target_video.mp4', 'reference_signal.csv', 'Round1_Baseline_None.mat')` | Generates native MathWorks `.mat` export |
| **Build Round 1 Archive** | `.venv\Scripts\python.exe scripts/package_final_submission.py` | Packages our `/Round1_Baseline/` `.zip` + SHA-256 |

---

## Live Outputs We Captured on Held-Out Subjects

All frames below were captured directly from our OpenCV pipeline on held-out validation recordings (we excluded UBFC restricted subjects `21` and `27`). The overlays highlight the anatomical vascular regions our tracker monitors: **Cyan** = Locked Face Box, **Green** = Forehead (Left/Center/Right), **Gold** = Glabella, **Pink** = Periocular, **Blue** = Left/Right Cheeks.

### Multi-Subject Anatomical Tracking & Instantaneous Window HR Inference

| Subject 13 (Glasses, Facial Hair) | Subject 33 (Glasses, High HR) | Subject 37 (Low Resting HR) | Subject 9 (Baseline Lab) |
| :---: | :---: | :---: | :---: |
| ![Subject 13 ROI](docs/assets/roi_subject13.png) | ![Subject 33 ROI](docs/assets/roi_subject33.png) | ![Subject 37 ROI](docs/assets/roi_subject37.png) | ![Subject 9 ROI](docs/assets/roi_subject9.png) |
| `GT: 110.0` \| `Pred: 107.0 BPM` | `GT: 113.5` \| `Pred: 114.8 BPM` | `GT: 55.0` \| `Pred: 56.0 BPM` | `GT: 107.0` \| `Pred: 111.3 BPM` |

### Recovered Pulse Waveform & 141-Bin Spectral Distribution (`Subject 13`)

![BVP Waveform and PSD](docs/assets/bvp_waveform_psd_subject13.png)

### Constraint Defenses & Eulerian Pulse Visualization (`C1`, `C7`, `EVM`)

| C1 Low-Light Stress (`~20 lux`) | LC-MSR Restored | C7 Surgical Mask (`50%` Occlusion) | Eulerian Pulse Amplification (`25x`) |
| :---: | :---: | :---: | :---: |
| ![C1 Low Light](docs/assets/c1_lowlight_raw.png) | ![LC-MSR Restored](docs/assets/c1_retinex_restored.png) | ![C7 Mask Gate](docs/assets/c7_mask_gated.png) | ![EVM Split](docs/assets/evm_subject13_split.png) |
| Raw low-photon input degrades green-channel SNR. | Our luminance-only Retinex restores contrast without shifting `R:G:B` ratios. | Our `MaskOcclusionDetector` zeroes cheek weights (`FH: 0.40`, `PO: 0.60`, `CHK: 0.00`). | We apply a `0.75–2.5 Hz` bandpass to highlight subtle blood-volume periodicity. |

---

## How We Designed the Architecture

- **Input & Context Masking:** We feed our model 30 Hz windows (`300` frames across `7` facial ROIs: `[R, G, B, POS]`) paired with camera-observable context (`ITA`, lux, FPS, mask ratio). Using `cam_cond_mask`, we zero out clinical labels (`age`, `SBP`, `DBP`, `SpO2`) so HR estimates rely purely on optical video signals.
- **Cross-Zone & Spectral Filtering:** We designed `CrossZoneVascularEncoder` to compute per-zone CHROM without subtracting inter-zone medians, preserving weak clinical pulse amplitude. In our `v4.0+` folds, we added closed-form linear detrending and `[0.72, 3.10 Hz]` zero-phase bandpass PSD filtering to suppress low-frequency drift below `0.7 Hz`.
- **30-Fold Prior-Suppressed Ensemble:** In our `v5.x` folds, we incorporated spectral prior suppression (`prior_scale=0.20–0.25`, `direct_hr_blend=0.05`), 5-band HR weighting, and EMA checkpoints, and we fuse all 30 folds via inverse aleatoric variance and negative Shannon entropy.

```mermaid
flowchart TD
    subgraph S1["1. Preprocessing Front-End (RGB Video + dt)"]
        direction LR
        S1A["Kalman + Re-ID\nTracker (C3)"] --> S1B["Luminance\nLC-MSR (C1)"]
        S1B --> S1C["CIE Lab ITA (C2)\n& Mask Gate (C7)"]
        S1C --> S1D["28-Ch Tensor\n(7 Zones @ 30 Hz)"]
    end

    subgraph S2["2. OmniPhysNet Backbone (292k params/fold)"]
        direction LR
        S2A["Cross-Zone Attn + CHROM\n& 4x Causal TCN"] --> S2B["2x ZOH Diagonal\nSSM (C5)"]
        S2B --> S2C["Factorized Attn (C6)\n+ BVP Head"]
        S2C --> S2D["141-Bin Spectral-\nHarmonic Head"]
    end

    subgraph S3["3. Hybrid Fusion, Smoothing & Export"]
        direction LR
        S3A["30-Fold Inv-Var\n+ Entropy Fusion"] --> S3C["Confidence-Gated Router\n(+ POS Fallback & CRLB)"]
        S3C --> S3D["Viterbi Smoother\n(<= 8 BPM/s)"]
        S3D --> S3E["Round1_*.mat (v7.3)\n+ CSV + MP4"]
    end

    S1 --> S2 --> S3
```

---

## How We Address the Seven Challenge Constraints (`C1–C7`)

| ID | Competition Constraint | Physical Challenge | Defense We Implemented | Source |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | Low Light | `<= 50 lux`, photon shot noise | Luminance-only 3-scale Retinex (`beta` sigmoid gate, bypass `> 136 lux`) | [`retinex.py`](src/preprocessing/retinex.py) |
| **C2** | Skin Tone & Vitiligo | Fitzpatrick I–VI, heterogeneities | CIE $L^*a^*b^*$ ITA-FiLM conditioning + IQR vitiligo sensing | [`ita.py`](src/preprocessing/ita.py) |
| **C3** | Motion & Bystanders | Multi-person frames, head motion | Kalman stabilization + upper-face Re-ID lock + Viterbi cap | [`face_tracker.py`](src/preprocessing/face_tracker.py) |
| **C4** | Low Camera Resolution | VGA / QVGA (`320x240`) | Relative proportional ROI mapping + area resampling | [`degradation.py`](src/preprocessing/degradation.py) |
| **C5** | Low Frame Rate & Bitrate | `<= 10 fps`, `<= 500 kbps` | $\Delta t$-parameterized ZOH SSM + GOP notch + 2f/0.5f penalty | [`trace_student.py`](src/models/trace_student.py) |
| **C6** | Elderly Subjects | Age `55–77` ward cohort | Hemodynamic vs. slow-texture split + 1-BPM comb head | [`omniphys.py`](src/models/omniphys.py) |
| **C7** | Surgical Mask Occlusion | `>= 40%` lower-face coverage | Per-ROI occlusion classifier zeroing covered cheeks | [`occlusion.py`](src/preprocessing/occlusion.py) |

---

## Results We Obtained (`OmniPhysNet v5.3` 30-Fold Ensemble)

We produced all results below by running [`evaluate_c1_c7_official.py`](scripts/evaluate_c1_c7_official.py) across our 30-fold ensemble (`v3.1`, `v3.3`, `v4.0`, `v5.0`, `v5.1`, and `v5.2`; `292,379` params/fold; `11.11 ms/window` GPU throughput; `100.0%` coverage). We trained across `1,983` clinical and laboratory recordings (`145` Sri Ramachandra, `34` UBFC, `71` `rppg_biases`, `111` `mcd_real`, and `1,622` `mcd_real_extra`; `361` core recordings for `v3.1/v5.1/v5.2`) and evaluated on `93` untouched subject-disjoint held-out recordings (`47` clinical, `8` UBFC, `21` MCD-rPPG, and `17` `rppg_biases`).

![C1-C7 MAE Benchmark](docs/assets/benchmark_c1_c7_mae.png)

### 1. Four-Cohort Performance Summary We Achieved

| Condition | Full Clinical (`192` rec) MAE / $r$ | Held-Out Clinical (`47` unseen) MAE / $r$ | Held-Out UBFC (`8` unseen) MAE / $r$ | Held-Out MCD+Bias (`38` unseen) MAE / $r$ |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **`9.39`** / **`0.607`** | **`9.75`** / **`0.431`** | **`1.72`** / **`0.994`** | **`5.52`** / **`0.598`** |
| **C1: Low Light (`<= 50 lux`)** | **`9.57`** / **`0.578`** | **`9.53`** / `0.380` | **`1.78`** / **`0.993`** | **`5.70`** / **`0.668`** |
| **C2: Dark Skin (`ITA <= -35°`)** | `9.84` / **`0.559`** | **`9.70`** / **`0.426`** | **`1.75`** / **`0.994`** | **`5.41`** / **`0.623`** |
| **C3: Motion & Bystanders** | **`9.50`** / **`0.599`** | **`9.04`** / `0.479` | **`1.73`** / **`0.994`** | **`5.76`** / `0.582` |
| **C4: Low Resolution (`QVGA`)** | **`9.06`** / **`0.631`** | **`9.85`** / **`0.408`** | **`1.68`** / **`0.994`** | **`5.48`** / **`0.619`** |
| **C5: Low FPS (`10 fps` + GOP)** | **`9.48`** / **`0.595`** | **`9.49`** / **`0.433`** | **`1.69`** / **`0.994`** | **`5.48`** / `0.597` |
| **C6: Aging (`55–77` yrs)** | **`7.31`** / `0.730` (`n=27`) | **`5.58`** / **`0.857`** (`n=4`) | — | **`1.31`** / **`0.954`** (`n=17`) |
| **C7: Surgical Mask (`>= 40%`)** | **`9.74`** / **`0.561`** | `11.36` / `0.225` | **`2.34`** / **`0.989`** | **`5.75`** / **`0.574`** |

- **Fitzpatrick Fairness Gap (`|C2 - Baseline|`):** We narrowed the light/dark MAE gap to **`0.45 BPM`** across all `192` clinical recordings and **`0.05 BPM`** on held-out unseen patients.
- **Held-Out Window Agreement (`bland_altman_verified.png`):** Across the `93` unseen subjects, we obtained **`MAE = 10.26 BPM`**, **`r = 0.505`**, and a Bland–Altman bias of `+3.85 BPM`.
- **End-to-End Video Bundle (`subject13`, `450` frames @ `29.8 fps`):** Our exported `Round1_Baseline_None.mat` passed validation (`True`) at **`13.81 ms`** `p95` frame latency, reaching **`MAE = 3.74 BPM`**, **`RMSE = 4.63 BPM`**, **`100.0%`** CRLB 95% coverage, and **`lag-r = 0.90`** windowed BVP correlation.

### 2. How Our Model Progressed (`v2.1` to `v5.3`)

We iterated through five architectural generations to eliminate low-frequency `1/f` drift, scale training with extreme-HR clinical data, and ensemble complementary fold families:

![Scatter and Bland-Altman](docs/assets/bland_altman_verified.png)

| Model Variant We Evaluated | Multi-Constraint Clinical MAE | Held-Out UBFC MAE | Masked Face MAE | What We Changed |
| :--- | :---: | :---: | :---: | :--- |
| **`OmniPhysNet v5.3` (1,983-Vid 30-Fold)** | **`9.75`** Unseen (`Mean 9.29`, `C3: 9.04`, `C6: 5.58`), **`5.52`** MCD+Bias (`C6: 1.31`) | **`1.72`** (`r=0.994`) | **`2.34`** (`r=0.989`), **`5.75`** Multi | `0.292M`/fold, Prior-Suppressed Clean-BP + CHROM + EMA, `11.11 ms/win` |
| **`OmniPhysNet v4.1` (1,280-Vid 15-Fold)** | `9.76` Unseen (`C3: 9.07`, `C6: 5.96`), `5.96` MCD+Bias (`C6: 1.96`) | `1.71` (`r=0.994`) | **`2.31`** (`r=0.990`), `5.67` Multi | `0.292M`/fold, Clean-BP + CHROM, `5.17 ms/win` |
| **`OmniPhysNet v3.2` (980-Vid 5-Fold)** | `9.99` Unseen (`C6: 6.30`, `r=0.951`), `6.57` MCD+Bias | `1.67` (`r=0.994`) | `2.28` (`r=0.990`) | `0.292M`/fold, 141-bin + CHROM |
| **`OmniPhysNet v3.1` (361-Vid 5-Fold)** | `8.42` Full / `10.21` Unseen (`5.21` MCD+Bias) | `1.98` (`r=0.992`) | `3.07` (`r=0.981`) | `0.292M`/fold, 141-bin + CHROM baseline |
| **`OmniPhysNet v2.1` (Prior 3-Fold)** | `7.82` Full / `12.11` Unseen (`r=0.168`) | `2.20` (`r=0.991`) | `3.07` | `0.275M`/fold, 71-bin baseline |

---

## Reproducing Our Setup & Usage

### 1. Environment Setup

```bash
git clone https://github.com/usmedishetty/SPC-RRU.git
cd SPC-RRU

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install "numpy<2.0" "pandas<3.0" scipy scikit-learn matplotlib opencv-python requests h5py onnxruntime torch pytest
```

### 2. Run Our Verification & Benchmarks

```bash
# Run our unit & integration test suite (14 tests)
python -m pytest -v

# Reproduce our 30-fold v5.3 evaluation across Baseline, C1-C7, UBFC & Multi-Domain cohorts
python scripts/evaluate_c1_c7_official.py
```

### 3. Run Round 1 Extraction & Build Our Submission Package

```bash
# Python CLI entrypoint (supports any RGB facial video + optional reference CSV)
python process_round1.py \
  --video path/to/facial_video.mp4 \
  --reference path/to/reference_signal.csv \
  --output_dir results/submission_package \
  --condition Baseline \
  --constraint None

# Generate our submission deliverables and zip archive
python scripts/generate_submission_artifacts.py
python scripts/package_final_submission.py
```

Inside **MathWorks MATLAB (R2024b+)**:

```matlab
results = process_round1('results/submission_package/target_video.mp4', ...
                         'results/submission_package/reference_signal.csv', ...
                         'results/submission_package/Round1_Baseline_None.mat');
```

We validate all exported `.mat` containers against the MATLAB v7.3 HDF5 schema (`facial_video`, `roi_data`, `reference_signal`, `processed_signal`, `metrics`, `params`) through `SubmissionMATExporter.validate_mat`.

---

## Our Repository Structure

```text
SPC-RRU/
├── process_round1.py                          # Top-level Round 1 Python CLI entrypoint
├── process_round1.m                           # Standalone MATLAB Round 1 processing script
├── src/
│   ├── preprocessing/
│   │   ├── face_tracker.py                    # Kalman + upper-face Re-ID 7-zone ROI tracker (C3)
│   │   ├── retinex.py                         # Lux-conditioned luminance LC-MSR (C1)
│   │   ├── ita.py                             # CIE L*a*b* ITA classifier & vitiligo index (C2)
│   │   ├── occlusion.py                       # Surgical mask detector & cheek gating (C7)
│   │   ├── degradation.py                     # Physical C1-C7 stress simulator
│   │   └── evm.py                             # Eulerian Video Magnification pulse demo
│   ├── classical/
│   │   ├── rppg_pos.py                        # Wang et al. Plane-Orthogonal-to-Skin (POS)
│   │   ├── rppg_chrom.py                      # Chrominance (CHROM) projection
│   │   ├── rppg_lgi.py / rppg_pbv.py          # LGI & Blood Volume Pulse vector baselines
│   │   ├── filter_bank.py                     # Causal 4th-order SOS Butterworth + GOP notch
│   │   └── harmonic_estimator.py              # Harmonic comb FFT, CRLB router & Viterbi decoder
│   ├── models/
│   │   ├── trace_student.py                   # ITA-FiLM TCN + parallel-scan ZOH Diagonal SSM
│   │   ├── omniphys.py                        # OmniPhysNet v5.3 ensemble architecture
│   │   └── biophysical_optics.py              # Kubelka-Munk SpO2 & Windkessel BP priors (R2-R3)
│   ├── evaluation/
│   │   ├── metrics.py                         # MAE, RMSE, Pearson r, Bland-Altman & coverage
│   │   └── crlb.py                            # Cramér-Rao Lower Bound variance floor
│   └── submission/
│       ├── process_round1.py / .m             # Ensemble + classical hybrid Round 1 orchestrator
│       └── mat_exporter.py                    # MATLAB v7.3 HDF5 writer & validator
├── models/
│   ├── checkpoints/                           # Our 30 active OmniPhysNet v5.3 fold checkpoints
│   └── pretrained/                            # YuNet face detector ONNX weights
├── scripts/
│   ├── train_clinical_omniphys.py             # 5-fold domain-stratified CV training script
│   ├── cache_mcd_real_videos.py               # HF MCD-rPPG video + 100Hz PPG extractor
│   ├── cache_rppg_biases.py                   # India + Sierra Leone rppg_biases extractor
│   ├── cache_ubfc_faces.py                    # UBFC-rPPG face trace & PPG extractor
│   ├── ingest_organizer_clinical.py           # Organizer clinical video ROI ingestion
│   ├── evaluate_c1_c7_official.py             # Official 4-cohort Baseline + C1-C7 evaluator
│   ├── generate_submission_artifacts.py       # .mat, CSV, MP4 & EVM submission asset builder
│   ├── generate_showcase_visuals.py           # OpenCV HUD frames & SVG->PNG evaluation plots
│   ├── build_report_pdf.py                    # Two-column IEEE technical PDF compiler
│   └── package_final_submission.py            # /Round1_Baseline/ packager & SHA-256 verifier
├── tests/
│   ├── test_pipeline.py                       # Preprocessing, classical DSP, router & MAT tests
│   └── test_omniphys.py                       # OmniPhysNet v3/v4/v5 forward & loss tests
├── report/
│   ├── IEEE_SPC_2027_Technical_Report_Round1.md
│   ├── FaceVitals_Technical_Report.tex
│   └── IEEE_SPC_2027_Technical_Report_Round1.pdf
├── docs/assets/                               # Our captured frames and evaluation figures
└── .spec/                                     # Project specifications and interface schemas
```

---

## Datasets We Used & Ethics

We trained and evaluated our models under each dataset's licensing and privacy rules:

- **Sri Ramachandra Hospital Clinical Dataset (`IEC/23/FEB/177/08`):** We processed `192` multimodal patient recordings under the IEEE SP Cup organizer agreement (`145` train / `47` held-out).
- **UBFC-rPPG (`IEEE TBME 2019`):** We cached `42` subjects with synchronized CMS50E finger oximeter PPG (`34` train / `8` held-out) and excluded subjects `21` and `27` from all visualizations, demos, and exported files per dataset privacy rules.
- **AiPEX-Lab `rPPG Biases`:** We extracted `88` clinical subjects (`India` + `Sierra Leone`, `71` train / `17` held-out) via `cache_rppg_biases.py`.
- **MCD-rPPG (`kyegorov/mcd_rppg`):** We streamed and cached `1,754` multi-camera hospital videos (`111` `mcd_real` + `1,622` `mcd_real_extra` training + `21` held-out `mcd_real`) paired with wall-clock timestamps and 100 Hz finger PPG via `cache_mcd_real_videos.py`.

---

## License

We release this codebase under the [MIT License](LICENSE). *This is a research prototype developed for the IEEE Signal Processing Cup 2027 and is not a certified clinical medical device.*
