# Round 2 Reconnaissance Report (`docs/round2_recon.md`)

**Date:** 2026-12-21  
**Phase:** Phase 0 — Read-Only Reconnaissance  
**Target Repository:** `https://github.com/usmedishetty/SPC-RRU` (Team FemtoSecSazz, IEEE SP Cup Team ID `28898`)  
**Pinned Round 1 Commit (`HEAD`):** `e865b878cd6caa525c5cc4110892f2c57bf76220` (2026-12-05T06:26:16Z — *"Regenerate C1-C7 benchmark plot, IEEE PDF report, and Round 1 submission zip"*)  
**Pinned Round 1 Git Root Tree SHA:** `1c79b150f4a6f7166385ee94571c2c0a20848edb` *(changes once `docs/` or `round2/` are committed; Round 1 immutability uses the tracked-path SHA-256 over `git ls-tree -r e865b878...` excluding `docs/` and `round2/`: `95` paths, `02099e340c95a1e7b4cf37d0f9016287513b37173c21fc5be209893da692f375`; stricter `106`-path check preserving `docs/assets/`: `df6f3888f9bedac932f289f3c0c1170314c93011e65b783302d9df2f1ab57dc0`)*  
**Source of Truth PDF:** `C:\Users\usmed\Downloads\2027-SP-Cup-Official-Document-FaceVitals.pdf` (637,257 bytes, SHA-256 `57B4CE6C2A2BEB255757B7097106687A56561ACF38446335E2E2EE7F7815CD55` — **not yet placed in `docs/official/`**)

> **Gate status & scope:** Read-only recon. Zero source files modified; zero model code written; zero datasets downloaded; zero packages installed. Active workspace `c:\Users\usmed\Desktop\SPC` was empty at start. Round 1 code was inspected via a sparse read-only checkout in conversation scratch storage (`--filter=blob:none`).

---

## 0. Critical Blockers Found Immediately

1. **Workspace is empty (no local `SPC-RRU` clone or checkpoints):** `c:\Users\usmed\Desktop\SPC` contains 0 files. `SPC-RRU` (`435.3 MB` GitHub repo) is not cloned on disk. All 30 `.pt` checkpoints are on GitHub (`models/checkpoints/`) and accessible, though full SHA-256 checksums require downloading the blobs.
2. **No datasets exist locally (`data/` absent and gitignored):** `.gitignore:68` excludes `data/`. No Sri Ramachandra clinical videos/NPZs, `organizer_clinical_metadata.csv`, UBFC-rPPG Dataset 1 or 2, `rppg_biases`, or MCD-rPPG files were found on this machine.
3. **Compute & software mismatch vs. Round 1:** Round 1 trained/benchmarked on an **RTX 4070 12 GB** (`report/IEEE_SPC_2027_Technical_Report_Round1.pdf` p. 5). This machine is an **Intel Core i5-1135G7 laptop (no CUDA GPU, 7.56 GB RAM / 0.59 GB free at audit, Python 3.14.5 with no ML packages installed, no MATLAB, no `ffmpeg`, no Raspberry Pi)**.
4. **SpO₂ ground-truth scarcity & placeholder trap:** `cache_ubfc_faces.py:143` (UBFC Dataset 2) and `cache_rppg_biases.py:139` (`rppg_biases`) hardcode `ground_truth_spo2 = 98.0`. Training/evaluating SpO₂ on cached Round 1 NPZs without filtering by real label provenance would silently corrupt results.
5. **Two PDF revisions in `Downloads` differ from GitHub:** `C:\Users\usmed\Downloads\IEEE_SPC_2027_Technical_Report_Round1.pdf` (243,002 bytes, SHA-256 `F5AA9D19655891FC273701FF6F73FBA8E4ED3ABE45757F788E20C806625F80D2`) and `..._Round1_.pdf` (2,198,527 bytes, SHA-256 `3F8421743D6387E5A751FDFC4AB3E023AAD089D7594D460A48A75F6E8D19AA95`) do not match GitHub's `report/IEEE_SPC_2027_Technical_Report_Round1.pdf` (1,821,462 bytes).
6. **Official PDF is not yet inside `docs/official/`:** It currently sits in `C:\Users\usmed\Downloads\`.

---

## 1. Round 1 Model (`OmniPhysNet v5.3`)

### 1.1 Framework, Versions, and Entry Points
- **Declared dependencies (`README.md:152`):** `numpy<2.0`, `pandas<3.0`, `scipy`, `scikit-learn`, `matplotlib`, `opencv-python`, `requests`, `h5py`, `onnxruntime`, `torch`, `pytest`. **No `requirements.txt`, `pyproject.toml`, or lockfile exists** in the repo; exact Round 1 package versions are not pinned.
- **Repository layout note:** There is **no `round1/` subdirectory**. Round 1 lives at the repository root (`src/`, `scripts/`, `models/`, `tests/`, `process_round1.py`, `process_round1.m`, `.spec/`, `report/`, `results/`).
- **Entry points:**
  - `process_round1.py` (thin wrapper) → `src/submission/process_round1.py:run_round1_pipeline` (offline video inference + export).
  - `process_round1.m` (standalone MATLAB script: Haar `vision.CascadeObjectDetector` + 3-zone POS + Welch comb; **does not invoke Python or `OmniPhysNet`**).
  - `scripts/evaluate_c1_c7_official.py:run_c1_c7_benchmark` (4-cohort evaluation on cached `.npz` tensors).
  - `scripts/train_clinical_omniphys.py:run_training_loop` (5-fold CV training).
  - `scripts/package_final_submission.py:package_final_submission` (`/Round1_Baseline/` zip builder).
  - `tests/test_omniphys.py` (4 tests) and `tests/test_pipeline.py` (10 tests) — 14 reported passing (`README.md:6`); **not re-run here** (no PyTorch/clone locally).

### 1.2 Checkpoints, Parameter Count, and MACs
- **Ensemble structure (`src/models/omniphys.py:711-778`):** `v5.3` loads **30 checkpoints** across 6 generations × 5 folds:
  - `v3` (`omniphys_v3_fold{0..4}.pt`, 3,545,258 B each) — 361-rec pool, CHROM, `clean_spec_bp=False`, `temp=1.0`, `prior_scale=1.0`, `direct_hr_blend=0.15`
  - `v33` (`omniphys_v33_fold{0..4}.pt`, 3,545,560 B each) — 980-rec pool (PDF p. 5)
  - `v4` (`omniphys_v4_fold{0..4}.pt`, 3,545,322 B each) — 1,280-rec pool, `clean_spec_bp=True`, `temp=2.0`
  - `v5` (`omniphys_v5_fold{0..4}.pt`, 3,536,618 B each) — 1,983-rec pool, `clean_spec_bp=True`, `temp=2.2`, `prior_scale=0.20`, `direct_hr_blend=0.05`, EMA
  - `v51`, `v52` (`omniphys_v51_fold{0..4}.pt`, `omniphys_v52_fold{0..4}.pt`, 3,536,920 B each) — 361-rec pool (PDF p. 5), `prior_scale=0.20–0.25`, `bin/wave scale=0.7/0.6`, `direct_hr_blend=0.05–0.15`
  - Detector weights: `models/pretrained/face_detection_yunet_2023mar.onnx` (232,589 B, Git blob SHA `f9beb3044f3791affe1c2f0932af31927e2e4705`).
- **Parameter count (reported in `README.md:9,101` and Round 1 PDF p. 1,5):**
  - Single fold: **292,379 parameters** (note: verify exact count per generation once `.pt` files are loaded).
  - Full 30-fold ensemble: **8,771,370 parameters** (35.1 MB FP32).
- **MACs / FLOPs:** **NOT measured** in Round 1 repo. Must be profiled in M1.
- **Reported latency (Round 1 PDF p. 5, RTX 4070 12 GB):** `11.11 ms` per 10 s window (30-fold ensemble); `13.81 ms` p95 frame front-end latency on demo video. CPU/Pi latency: **unmeasured**.
- **Checksums:** Full SHA-256 checksums of `.pt` binaries are **PENDING local clone** (blobs were excluded by sparse checkout). Git blob SHAs verified from `git ls-tree HEAD`:

| Checkpoint | Bytes | Git Blob SHA-1 | Checkpoint | Bytes | Git Blob SHA-1 |
|---|---:|---|---|---:|---|
| `omniphys_v3_fold0.pt` | 3,545,258 | `23133c978fd86c4e6630057ee73f6471cf80ad54` | `omniphys_v5_fold0.pt` | 3,536,618 | `87a9aa6e371a7d1014d3e7c7f0ceaef3c00e00b3` |
| `omniphys_v3_fold1.pt` | 3,545,258 | `701c250d22310b6ad698d0d8137fc4fb55a4f6a9` | `omniphys_v5_fold1.pt` | 3,536,618 | `4a50ca2e89a69023b33b078ac329a097c6dda382` |
| `omniphys_v3_fold2.pt` | 3,545,258 | `e9bc4190b2e486faa2b1b27485150eef6b7c8d29` | `omniphys_v5_fold2.pt` | 3,536,618 | `3d7ffa959edede653be144bbfdd805fe06a562f9` |
| `omniphys_v3_fold3.pt` | 3,545,258 | `666d3b9549d6cb80f1af575733b94be9e8b796a0` | `omniphys_v5_fold3.pt` | 3,536,618 | `7b14e23730bce8e16a269d62abca81bc2defe1c3` |
| `omniphys_v3_fold4.pt` | 3,545,258 | `8185c6061b2f971202fdab45db48655d5596b457` | `omniphys_v5_fold4.pt` | 3,536,618 | `038820cf502ec3b07c11873d0a8d1a62ea5c410e` |
| `omniphys_v33_fold0.pt` | 3,545,560 | `a28c84d7d35b174d46a3afe9fd3ee96f25520521` | `omniphys_v51_fold0.pt` | 3,536,920 | `4378afc237e4b6a7e3b15effb30830b91902bffa` |
| `omniphys_v33_fold1.pt` | 3,545,560 | `38aaefeac4d365d16c058339ed6020da0ad5bf4c` | `omniphys_v51_fold1.pt` | 3,536,920 | `1be5339f8fc7fc0143fcfbde8de22872a68d59f4` |
| `omniphys_v33_fold2.pt` | 3,545,560 | `9cde7c02c605ca35688ab2f164f5292382df027a` | `omniphys_v51_fold2.pt` | 3,536,920 | `c68408cc140208f66384b8215b9bbcfc55c03d3a` |
| `omniphys_v33_fold3.pt` | 3,545,560 | `6fcc2d325ed5b9ef22c81e7de8181b2cc8d2cc0f` | `omniphys_v51_fold3.pt` | 3,536,920 | `1427fd53a226d066325426d8305cb46b1baabe10` |
| `omniphys_v33_fold4.pt` | 3,545,560 | `2f490f29feb61c6a75303fa7cc85a01496904ff7` | `omniphys_v51_fold4.pt` | 3,536,920 | `c6ec05411c5c9d3b13454f08347bd721201c0fa0` |
| `omniphys_v4_fold0.pt` | 3,545,322 | `0ad54a54e787a93295f90b5660a705ad44908736` | `omniphys_v52_fold0.pt` | 3,536,920 | `18bc111c10295c5c2446b8a50ee2f486edaa5a4a` |
| `omniphys_v4_fold1.pt` | 3,545,322 | `88f77d6f9ba888fe069cd0f13cae841a32e71997` | `omniphys_v52_fold1.pt` | 3,536,920 | `9fe594c297e75224328f492d0596048d5ab05e66` |
| `omniphys_v4_fold2.pt` | 3,545,322 | `e378e89ca81445f6e1334c5354449a46a3a97c9f` | `omniphys_v52_fold2.pt` | 3,536,920 | `1e9ef24e7c06157ccc6b1a21b69fc457f69c8566` |
| `omniphys_v4_fold3.pt` | 3,545,322 | `21d8450f2ed4092f102fee200a6deccebfc7436c` | `omniphys_v52_fold3.pt` | 3,536,920 | `32ac38511200af8a84979f7f7d2413b29c25e5f4` |
| `omniphys_v4_fold4.pt` | 3,545,322 | `93a046c4db38548fda5f474d7518c5b877041784` | `omniphys_v52_fold4.pt` | 3,536,920 | `b85162da491a015b3c26673af8feaaaddd555fc0` |

### 1.3 Input Specification, Output Specification, Loss & Recipe
- **Input tensor (`scripts/train_clinical_omniphys.py:25-27,271-296`, `src/submission/process_round1.py:41-92`):**
  - **Window length:** `T = 300` frames (`CANONICAL_WINDOW`, 10.0 s at `CANONICAL_FS = 30.0 Hz`). Short clips are reflect-padded (`mode="reflect"`).
  - **Color space / ROI:** RGB (converted from OpenCV BGR). Model operates on **7-zone scalar traces, NOT image crops**. Resolution-invariant fractional ROI boxes inside tracked face box (`src/preprocessing/face_tracker.py:381-390`).
  - **Zone ordering (`ZONE_ORDER`, `process_round1.py:41-49`, `train_clinical_omniphys.py:189-197`):** `0: forehead`, `1: left_forehead`, `2: glabella`, `3: right_forehead`, `4: left_periocular`, `5: right_periocular`, `6: left_cheek`. **Note:** `right_cheek` is extracted by `FacialROITracker` (`face_tracker.py:20`) and used by `MaskOcclusionDetector`, but **dropped** from `c28`!
  - **Channels (`[B, 28, 300]`):** 4 channels per zone `[R, G, B, POS]`. Each RGB trace is resampled to 30 Hz, normalized `rgb / (mean_c + 1e-5) - 1.0`, zero-phase 3rd-order Butterworth bandpassed `[0.65, 3.2 Hz]` (`sosfiltfilt`), divided by joint ROI RMS (`+ 1e-6`), and soft-clipped `4 * tanh(x / 4)`. POS (`win_sec=1.6`) is independently bandpassed, std-scaled, and soft-clipped `4 * tanh(x / 4)`.
  - **Condition vector (`cond: [B, 8]`):** `[ita_deg, lux, fps, age, sbp, dbp, spo2, occlusion_frac]`, multiplied by `cam_cond_mask = [1, 1, 1, 0, 0, 0, 0, 1]` (`omniphys.py:425`) so `[age, sbp, dbp, spo2]` are zeroed before `cond_embed`.
  - **Temporal spacing `delta_t`:** Optional `[B, T]`; **not passed** by `predict_ensemble_batch` (`omniphys.py:802`), which defaults to `1/30 s` (`omniphys.py:664`).
  - **Note on input resolution:** `ingest_organizer_clinical.py:83` resizes clinical video frames to `640×480` before ROI extraction. `cache_ubfc_faces.py` operates on pre-cropped `128×128` faces. `cache_rppg_biases.py` reads pre-cropped forehead (`60×30`) and cheek (`25×25`) AVIs.
- **Output spec (`omniphys.py:680-708, 841-848`):**
  - Single-model `forward()`: `waveform [B, T]`, `latent_z`/`z_hemo [B, 64]`, `z_tex [B, 16]`, `h_hr [B, 32]`, `zone_weights [B, 7]`, `ssm_states`, `hr` (`pred, fused, spec_hr, bin_hr, wave_hr, spec_conf, bin_conf, wave_conf, mix_conf, spec_logits, bin_logits, wave_logits, unc, var, crlb_var`), plus auxiliary `spo2`, `sbp`, `dbp` dicts.
  - Ensemble `predict_ensemble_batch()`: `hr [B]`, `conf [B]`, `mix_conf [B]`, `unc [B]`, `waveform [B, T]`, `wave_entropy [B]`. Uses inverse-variance (`1/(unc^2 + 1)`) weighting across folds and negative-entropy weighting across `[spec, bin, wave]` heads (`omniphys.py:807,827`).
- **Loss (`OmniPhysComprehensiveLoss`, `omniphys.py:851-1116`):**
  - Lag-tolerant negative Pearson (`max_lag=5`, `λ=1.50`, masked by `has_real_wave`), SmoothL1 HR (`λ=0.65`: `0.4·pred + 0.6·fused`), soft-bin KL (`λ_bins=2.0`: `1.25·spec + 1.0·bin + 1.0·wave`; `bin_sigma=1.25` in v5, `1.5` in v3/v4, `2.5` in v2), octave suppression (`λ_octave=0.35` in v3+), harmonic ODE residual (`λ=0.15`), harmonic comb (`λ=0.25`), freq-target ±0.12 Hz (`λ=1.50`), fairness std + 0.5×range (`λ=0.25`, `0.30` in v5), Gaussian NLL uncertainty (`λ=0.05`), spectral band/entropy (`λ=0.25/0.15`), motion decorrelation (`λ=0.15`).
  - **Unused priors:** `self.km_prior` (`DifferentiableKubelkaMunkPrior`) and `self.wk_prior` (`DifferentiableWindkesselPrior`) are instantiated at `omniphys.py:903-904` but **never invoked** in `forward()`.
- **Training recipe (`train_clinical_omniphys.py:804-1010`):** AdamW (`lr=3e-4`, `wd=2e-4` or `5e-4` in v5), CosineAnnealingLR (`eta_min=0.03·lr`), `batch_size=64`, `6000` sampled windows/epoch via `WeightedRandomSampler` (domain ratios `org:0.34, ubfc:0.24, bias:0.16, mcd:0.26` in v5 + 5-band inverse HR weighting), 60 epochs + 25 polish epochs at `0.2·lr`, EMA `0.995/0.990` (v5), `SPEED_AUG` `0.82–1.26×`, feature-space `apply_unit_stress` augmentation.

### 1.4 Round 1 Split & Reported Baseline Metrics (HR)
- **Split (`train_clinical_omniphys.py:445-513`):** `seed=42`, `val_frac=0.20` per cohort independently:
  - **1,983 training pool:** `145` Sri Ramachandra clinical, `34` UBFC, `71` `rppg_biases`, `111` `mcd_real`, `1,622` `mcd_real_extra`. Inside each fold (`_split_within_pool`, seed `777 + hash(dom)`), 80/20 subject-disjoint internal split — meaning **every recording in `tr_pool` was trained on by 4 of 5 folds in the 30-fold ensemble!**
  - **93 strictly held-out recordings (0 overlap with all 30 folds):** `47` clinical (`390` windows), `8` UBFC (`180` windows), `21` `mcd_real` + `17` `rppg_biases` (`38` combined, `1,631` windows).
  - **Split-reproducibility warning:** `collect_quality_real_recordings` lines 473–478 concatenate `legacy_vids` (`data/cached_features/video*_*.npz`) with `org_files` before shuffling! If `legacy_vids` are absent, the `organizer` train/val split changes unless exact split ID lists are committed!
- **Reported Round 1 Metrics (`results/c1_c7_official_benchmark.json`, timestamp `2026-12-04 18:45:52`, stride 75 frames = 2.5 s, Viterbi `max_bpm_jump=8.0`):**

| Condition | Full Clinical (`192` rec, `1498` win) Subj MAE / Win MAE / RMSE / r | Held-Out Clinical (`47` rec, `390` win) Subj MAE / Win MAE / RMSE / r | Held-Out UBFC (`8` rec, `180` win) Subj MAE / Win MAE / RMSE / r | Held-Out MCD+Bias (`38` rec, `1631` win) Subj MAE / Win MAE / RMSE / r |
|---|---|---|---|---|
| **Baseline** | 9.39 / 10.79 / 12.70 / 0.607 | **9.75** / 10.66 / 12.87 / **0.431** | **1.72** / 4.09 / 2.01 / **0.994** | **5.52** / 9.31 / 8.79 / **0.598** |
| **C1** (tensor stress) | 9.57 / 10.87 / 13.10 / 0.578 | 9.53 / 10.92 / 13.27 / 0.380 | 1.78 / 4.13 / 2.09 / 0.993 | 5.70 / 9.37 / 8.36 / 0.668 |
| **C2** (`cond[0]=-35°` only) | 9.84 / 11.24 / 13.41 / 0.559 | 9.70 / 10.82 / 13.00 / 0.426 | 1.75 / 4.16 / 2.03 / 0.994 | 5.41 / 9.14 / 8.46 / 0.623 |
| **C3** (motion sine only) | 9.50 / 11.07 / 13.21 / 0.599 | 9.04 / 10.28 / 12.55 / 0.479 | 1.73 / 4.08 / 2.03 / 0.994 | 5.76 / 8.95 / 8.57 / 0.582 |
| **C4** (0.08 Gauss noise) | 9.06 / 10.47 / 12.25 / 0.631 | 9.85 / 10.70 / 13.03 / 0.408 | 1.68 / 4.09 / 1.97 / 0.994 | 5.48 / 9.47 / 8.73 / 0.619 |
| **C5** (10 fps + 2.5 Hz ripple) | 9.48 / 10.86 / 13.07 / 0.595 | 9.49 / 10.62 / 12.90 / 0.433 | 1.69 / 4.07 / 1.98 / 0.994 | 5.48 / 9.18 / 8.57 / 0.597 |
| **C6** (real **age ≥ 55**) | 7.31 / 8.78 / 8.79 / 0.730 (`n=27, 211w`) | 5.58 / 7.21 / 6.75 / 0.857 (`n=4, 32w`) | — | 1.31 / 3.58 / 2.23 / 0.954 (`n=17, 493w`) |
| **C7** (ROI 6 zeroed) | 9.74 / 11.24 / 13.16 / 0.561 | 11.36 / 12.30 / 14.61 / 0.225 | 2.34 / 4.55 / 2.67 / 0.989 | 5.75 / 9.42 / 8.85 / 0.574 |

- **Pooled unsmoothed held-out window agreement (Round 1 PDF Table III, 93 rec, stride 150 frames):** `MAE = 10.26 BPM`, `r = 0.505`, Bland–Altman bias `+3.85 BPM`, 95% LoA `−23.8 to +31.5 BPM`.
- **Single-video submission bundle (`Subject013`, 450 frames @ 29.8 fps, `process_round1.py`):** `MAE = 3.74 BPM`, `RMSE = 4.63 BPM`, CRLB coverage `100.0%`, `lag-r = 0.90`.

---

## 2. Tap Points (`src/models/omniphys.py`)

For batch `B`, sequence length `T` (typically `300` @ 30 Hz), `latent_dim=64`, `ssm_state_dim=16`, `hr_n_bins=141` (verify per ckpt):

| Stage / Attribute | Type | Output Shape | Notes / Line |
|---|---|---|---|
| `cam_cond_mask` + `cond_embed` | `Buffer` + `MLP(8→32→32)` | `c_embed: [B, 32]` | Masks indices 3–6 (`age,sbp,dbp,spo2`), lines 425, 562–563 |
| `zone_encoder` | `CrossZoneVascularEncoder` | `zone_feat [B, 64, T]`, `zone_spectra [B, 3\|4, N_bins]`, `zone_weights [B, 7]`, `zone_ctx [B, 48]` | Computes per-zone CHROM (`use_cm_chrom`), 2-layer `d=48` Transformer over 7 zones + cond token, dead-zone `-25` logit mask, lines 105–273, 565 |
| `stem` + `zone_gamma * zone_feat` | `Conv1d(28→64, k=3)` | `[B, 64, T]` | Line 569 |
| `tcn_blocks[0..3]` | 4× `CausalDepthwiseConv1dBlock` (`d=1,2,4,8`) | `[B, 64, T]` | Full `T=300` preserved (**no temporal downsampling**), lines 412–417, 570–571 |
| `ssm_layer1`, `ssm_layer2` | 2× `ContinuousTimeDiagonalSSM` (`N=16`) | `feat_ssm: [B, 64, T]` | ZOH diagonal scan; supports `delta_t` and `ssm_states`, lines 447–448, 573–576 |
| **`factorized_attn`** | `FactorizedPhysAttention(64, rank=8)` | **`feat: [B, 64, T]`** | **Primary feature-extractor end (tap point via forward hook)**, lines 449, 577 |
| **`hemo_proj`** | `Conv1d(64→64, k=1)` | `z_hemo_seq: [B, 64, T]`; pooled `z_hemo [B, 64]` | Line 451, 579, 584 |
| `tex_proj` | `Conv1d(64→16, k=1)` | `z_tex_seq: [B, 16, T]`; pooled `z_tex [B, 16]` | Line 452, 580, 585 |
| **`waveform_head`** | `Conv1d(64→32→32→1, k=5,5,1)` | **`waveform: [B, T]`** | **Built-in BVP waveform anchor**, lines 454–460, 581 |
| `spectral_head` | `SpectralHarmonicHead` | `spec_logits [B, N_bins]`, `spec_summary [B, 48]` | Lines 462–469, 594 |
| **HR head start:** `hr_feat` + `hr_freq_proj` | `Linear(96→32)` + `Linear(224→32)` | `h_hr: [B, 32]` | Lines 471–472, 607–609 |
| HR outputs: `hr_head`, `hr_bin_head`, `hr_bin_proj` | `Linear` | `hr_out [B, 2]`, `bin_logits [B, N_bins]` | Last 1–2 layers eligible for Stage 3 only under HR guard, lines 473–475, 610–616 |
| Existing aux stubs: `spo2_head`, `bp_head` | `Linear(132→2)`, `Linear(132→4)` | `spo2_out`, `bp_out` | Untrained/weak; **buggy DC RoR input** (see §4.1), lines 479–480, 638–656 |

- **Zero-modification tapping:** Registering PyTorch `register_forward_hook` on `factorized_attn` / `hemo_proj` / `tex_proj` extracts `[B, 64, T]` and `[B, 16, T]` **without editing `src/models/omniphys.py`**.
- **Important multi-generation caveat & Architecture v2 update:** Because `v5.3` averages 30 folds from 6 training generations, hidden feature spaces across folds are **not aligned** for raw averaging. **Architecture v2 therefore uses aligned Round 1 *semantic outputs* (`waveform`, `zone_weights`, `spec_logits`, `bin_logits`, `wave_logits`, `wave_entropy`, `mix_conf`, `unc`) plus 8 raw gamma-linearized RGB zones (`right_cheek` included, weighted by its own SQI) as the default shared representation — NO hidden-feature tap by default.** Single-fold hidden-feature tapping (`factorized_attn` hook above) is retained **only as an ablation**. For any recording in Round 1's training pool, anchors use **out-of-fold (OOF) Round 1 folds only** (see `docs/round2_architecture.md §2.2`).

---

## 3. rPPG Anchor Assessment

- **Does Round 1 expose a waveform?** **YES.** Both `OmniPhysNet.forward()` (`omniphys.py:681`) and `OmniPhysNet.predict_ensemble_batch()` (`omniphys.py:846`) return **`waveform: [B, T]`** (ensemble-averaged z-scored BVP at 30 Hz, supervised with lag-tolerant Pearson loss on real PPG waves from UBFC/MCD).
- **Available spectral anchor features:** `spec_logits`, `bin_logits`, `wave_logits` (`[B, 141]`), `wave_entropy`, `mix_conf`, `unc`, and `zone_weights`. From `waveform`, we can extract `f0`, harmonic ratio (`P(2f0)/P(f0)`), instantaneous phase (Hilbert), and narrowband spectral SNR without modifying Round 1.
- **Fallback for anchor dropout / low SQI:** Existing `src/classical/rppg_pos.py` (POS) and `src/classical/rppg_chrom.py` (CHROM) can be called directly.

---

## 4. Preprocessing, Round 1 Bugs Found, and C1–C7 Reality Audit

### 4.1 Code-Level Bugs & Gaps Discovered in Round 1 (DO NOT carry into Round 2)
1. **SpO₂ RoR DC bug (`src/models/omniphys.py:638-646`):** `omniphys.py` computes `dc_r = torch.mean(x_channels[:, 0, :])` on `x_channels`, which is **already zero-mean bandpass-filtered, RMS-normalized, and `4*tanh(./4)` compressed** (`process_round1.py:74-77`). Real optical DC is destroyed before `OmniPhysNet` sees it; furthermore, it reads only channel `0..2` (`forehead`) instead of per-ROI un-bandpassed RGB.
2. **MAT v5 vs. v7.3 bug (`src/submission/mat_exporter.py:138, 197`):** Despite `README.md`, `.spec/Schema.md`, and the PDF report claiming "MATLAB v7.3 HDF5", `mat_exporter.py` uses `scipy.io.savemat(..., do_compression=True)` (classic v5, 2 GB limit!), and `validate_mat` uses `scipy.io.loadmat` (cannot read v7.3 HDF5). **Confirmed experimentally:** `results/submission_package/Round1_Baseline_None.mat` lacks the HDF5 superblock magic header. By contrast, `process_round1.m:193` correctly passes `'-v7.3'`.
3. **GOP notch silently disabled during C5 training/eval (`scripts/train_clinical_omniphys.py:126`):** `PhysiologicalFilterBank.remove_codec_gop_flicker` (`src/classical/filter_bank.py:49`) returns immediately `if fps > 15.0`. Passing `fps=CANONICAL_FS` (`30.0`) makes the C5 notch a **no-op** in `apply_unit_stress`. Also `remove_codec_gop_flicker` uses non-causal `filtfilt`.
4. **Placeholder SpO₂ = `98.0` in non-clinical caches:** `cache_ubfc_faces.py:143` and `cache_rppg_biases.py:139` write `ground_truth_spo2 = 98.0` for datasets that have **no SpO₂ labels**. `cache_mcd_real_videos.py:180` and `ingest_organizer_clinical.py:130` also silently default `NaN` SpO₂ to `98.0`!
5. **`right_cheek` dropped in `c28`:** `face_tracker.py:20` extracts `right_cheek`, but `ZONE_ORDER` (`process_round1.py:41-49`) keeps `forehead` + 6 sub-zones and omits `right_cheek`.
6. **Hardcoded `age=25, sbp=120, dbp=80, spo2=98` in `process_round1.py:251`:** Harmless for HR (`cam_cond_mask` zeroes indices 3–6), **must never be passed to SpO₂**!
7. **Haar fallback vs. YuNet (`face_tracker.py:64-79`, `process_round1.py:127`):** `process_round1.py:127` does **NOT pass `yunet_model_path`** to `FacialROITracker(...)`! It silently runs Haar Cascade in production even though `face_detection_yunet_2023mar.onnx` is in the repo and used during ingestion!
8. **8-bit OpenCV Lab quantization (`src/preprocessing/ita.py:29-33`):** Uses `cv2.COLOR_RGB2LAB` on `uint8` instead of float64 D65 sRGB→Lab (MATLAB `rgb2lab`). Small rounding bias on dark/low-light skin should be unit-tested.
9. **Bilateral filtering before mean RGB (`face_tracker.py:287,399`):** `bilateralFilter(d=5, sigmaColor=25, sigmaSpace=25)` is run on every ROI crop before averaging. Verify in Round 2 whether this distorts Path A AC/DC ratios (especially under C1 noise).
10. **C5 stride mismatch:** `evaluate_c1_c7_official.py:60` uses 75-frame stride (2.5 s), `process_round1.py:252` uses 15-frame stride (0.5 s) with 5 s classical router window (`line 278`).

### 4.2 Existing Preprocessing & C1–C7 Coverage Audit
| Constraint | Round 1 Module | What Round 1 Actually Tested | Gap for Round 2 |
|---|---|---|---|
| **C1** Low light (≤ 50 lux) | `retinex.py` (LC-MSR, `β` sigmoid at 50 lux, bypass > 136 lux), `degradation.py` (photon shot + read noise) | **Tensor-level Gaussian noise only** (`apply_unit_stress`); Retinex bypassed in cached benchmark | Must run **raw-video** C1 (PDF MATLAB recipe + physical noise) and check Retinex impact on R/B chromaticity for SpO₂ |
| **C2** Skin tone & vitiligo | `ita.py` (glare/shadow mask `L*∈[12,95]`, IQR `σ_ITA`, Sobel vitiligo flag), `ITA-FiLM` | **Overwrote `cond[0] = -35°` only** (zero true skin-tone parity test!) | Must stratify on **real** Fitzpatrick/Von Luschan + ITA bins (`rgb2lab`-matched) and report per-type deviation |
| **C3** Multi-person | `face_tracker.py` (6-state Kalman + 128-D upper-face Lab/HOG/gray Re-ID, `cos ≥ 0.62`, max coast 45) | 1.1 Hz sine added to tensors + unit test on synthetic 2-face frame | Must run **real 2-face video composites** measuring target-lock accuracy & bystander HR/SpO₂ contamination |
| **C4** Low resolution | Relative fractional ROI boxes, `degradation.py` (`INTER_AREA` + optional JPEG) | **0.08 Gaussian noise on tensors** (no downsampling!) | Must run **raw-video bicubic downsample** to `640×480` (VGA) and `320×240` (QVGA) |
| **C5** ≤ 10 fps, ≤ 500 kbps | `ContinuousTimeDiagonalSSM` (`Δt` ZOH), `filter_bank.py` notch, Lomb–Scargle in `harmonic_estimator.py` | 10 fps linear-interp + 2.5 Hz sine on tensors (**notch disabled!** no codec!) | Must run **real `ffmpeg` MPEG-4/H.264 ≤ 500 kbps + ≤ 10 fps** re-encoding and pass real `Δt` |
| **C6** Aging skin (60–70+) | `bilateral_diffuse_split` (`face_tracker.py:280`), Gabor wrinkles (`degradation.py:113`) | Real subjects **age ≥ 55** (`n=27` full, `n=4` held-out clinical, `n=17` MCD+bias) | Must split **60–70+ separately** from `55–59`; add supplementary micro-texture perturbation matching PDF `imfilter` |
| **C7** Mask ≥ 40% lower face | `occlusion.py` (subject-relative Lab `Δchroma`/`ΔL` vs forehead; hard-zeroes cheeks) | ROI 6 zeroed on tensors (`c28[24:28]=0`) | Must run **raw-video landmark-aligned polygon mask ≥ 40%** covering lower face (note `left_cheek` is only zone 6 in `c28`) |

---

## 5. Local Environment Audit

| Component | This Machine (Measured) | Round 1 Machine (Reported) | Impact |
|---|---|---|---|
| **OS** | Windows 10 Home SL `10.0.19045` | Windows (PowerShell `.venv`) | Pathing compatible |
| **CPU** | 11th Gen Intel Core i5-1135G7 @ 2.40 GHz (4C / 8T) | Not specified | Adequate for NumPy/classical/small ONNX; slow for multi-seed training |
| **GPU** | Intel Iris Xe Graphics (integrated; **no NVIDIA/CUDA**) | RTX 4070 12 GB | Training must run on remote/Colab/Round 1 host GPU; local CPU only for light dev/inference |
| **RAM** | **7.56 GB total (0.59 GB free at audit)** | Not specified | Tight for large video `.mat` arrays & multi-worker loaders |
| **Disk (`C:`)** | 40.86 GB free / 479.3 GB total | — | Tight once `SPC-RRU` (435 MB) + raw videos + v7.3 `.mat` files land |
| **Python** | `3.14.5` — *Correction after initial Phase 0 check:* `C:\Python314\python.exe` lacks stdlib/pip, **but the WindowsApps `python` alias on PATH has the full ML stack**: `torch 2.13.0+cpu` (`cuda=False`), `numpy 2.4.4`, `scipy 1.18.1`, `h5py 3.16.0`, `cv2 5.1.0`, `pandas 2.3.3`, `sklearn 1.9.0`, `onnxruntime 1.29.0`, `onnx 1.22.0`, `matplotlib 3.11.1`, `pytest 9.1.1`. Exact Round 1 checkpoint params verified on CPU: **`292,379` / fold × `30` = `8,771,370` total** (`matched=170, missing=0, skipped=0` on all 30 folds). | Python + PyTorch + OpenCV + SciPy + h5py + onnxruntime | Laptop is **editing-only** per approved decision; training & data stay on RTX 4070 host |
| **MATLAB** | **Not installed** (`C:\Program Files\MATLAB` absent) | R2024b+ referenced in README | Cannot verify `.mat` open or ONNX import inside MATLAB on this machine |
| **`ffmpeg`** | **Not on PATH** | Not specified | Needed for real H.264/MPEG-4 ≤ 500 kbps C5 re-encoding |
| **Raspberry Pi** | **Not attached / unavailable** | Not tested in Round 1 | Round 2 Pi step limited to ONNX Runtime CPU proxy unless Pi provided |
| **Node / Git** | `node.exe` present; `git 2.55.0.windows.5` | — | OK |

---

## 6. Data Audit (§4)

**Status:** **NO datasets exist on this machine.** All counts below come from Round 1 repo code (`README.md`, `scripts/*.py`, `results/c1_c7_official_benchmark.json`). Every statistic not explicitly logged in Round 1 files is marked **`UNVERIFIED — data/ absent`**. **No number is guessed or fabricated.**

| Dataset | Role & Compliance | Recordings / Subjects (from Round 1 repo) | fps / Resolution / Lux | Fitzpatrick / Von Luschan & Age | Real SpO₂ Labels? | SpO₂ Range / Var / Dropout |
|---|---|---|---|---|---|---|
| **Sri Ramachandra Hospital Clinical** (`IEC/23/FEB/177/08`) | Primary clinical HR + SpO₂ + BP. Requires signed legal/copyright agreement; **keep raw data out of git & third-party services** | **192 rec** (`145` train / `47` held-out; exact unique patient count **UNVERIFIED**) | `ingest_organizer_clinical.py:83` resizes to `640×480`; native fps/res/lux **UNVERIFIED** | Metadata has `SKIN TONE`, `AGE`, `GENDER`, `Ward`; `n=27` age ≥ 55 (`4` held-out); `60–70+` count **UNVERIFIED**; Von Luschan scale **UNVERIFIED** | **Metadata CSV has `SpO2` column** (`ingest_organizer_clinical.py:130`), **1 scalar per recording** (no continuous waveform verified; NaN defaulted to `98.0`!) | **UNVERIFIED — data/ absent** (must audit non-NaN count, range, within-subject variance, sentinel `0`/`127`!) |
| **UBFC-rPPG Dataset 1** (`gtdump.xmp`, Open, PDF Ann. 1) | Public SpO₂ continuous time series (8 videos, CMS50E) | **0 cached** in Round 1 (not in `cache_ubfc_faces.py`); 8 videos per PDF p. 17 | Native fps/res/lux **UNVERIFIED** (PDF Ann. 1: open) | **UNVERIFIED** | **YES — Col 3 = SpO₂, Col 1 = ms, Col 2 = HR, Col 4 = PPG** (PDF p. 17) | **UNVERIFIED** (not downloaded) |
| **UBFC-rPPG Dataset 2** (`ground_truth.txt`, Open, PDF Ann. 1) | Public HR + PPG only (**exclude subjects 21 & 27 from visuals**) | **42 videos** (`34` train / `8` held-out in Round 1) | `~30 fps`, `640×480` (uncompressed; Round 1 cached as `128×128` face zip); lux **UNVERIFIED** | Estimated via ITA in Round 1; exact dist & age **UNVERIFIED** | **NO** (`cache_ubfc_faces.py:143` **hardcodes `98.0`!**) | N/A — **MUST EXCLUDE from SpO₂!** |
| **AiPEX-Lab `rppg_biases`** (India & Sierra Leone, Open, PDF Ann. 1) | Public HR + skin-tone fairness (mean HR per video only) | **88 videos** (`71` train / `17` held-out in Round 1) | `~15 fps` (`cache_rppg_biases.py:49`), pre-cropped `60×30` FH / `25×25` cheeks; lux **UNVERIFIED** | India + Sierra Leone (per-subject Von Luschan/Fitzpatrick **UNVERIFIED**) | **NO** (`cache_rppg_biases.py:139` **hardcodes `98.0`!**) | N/A — **MUST EXCLUDE from SpO₂!** |
| **MCD-rPPG** (`kyegorov/mcd_rppg`, HF, ACM MM'25) | Multi-view HR + 100 Hz PPG + **potential `saturation` SpO₂ column** (not listed in PDF Ann. 1!) | **1,754 cached videos** (`111` `mcd_real` + `1,622` `mcd_real_extra` train; `21` `mcd_real` held-out; 600 subjects per ChromaPulse doc) | `640×480` MPEG-4, variable wall-clock fps (~24–30 fps), before/after exercise; lux **UNVERIFIED** | `db.csv` has `age` (26 aged ≥ 60 per ChromaPulse doc); Fitzpatrick **UNVERIFIED** | **POTENTIAL — `cache_mcd_real_videos.py:180` reads `row_dict.get("saturation", 98.0)`**! Actual non-NaN count, sensor provenance, and variance **UNVERIFIED** | **UNVERIFIED — data/ absent** (critical first check once `db.csv` is accessible!) |
| **Self-collected IRB dataset** | Optional supplementary C1–C7 + SpO₂ | **None found** | — | — | Requires IRB approval + informed consent verified in initial judging round (PDF p. 8, 11) | — |

**Raw RGB availability for Path A RoR:**
- `ingest_organizer_clinical.py:122` and `cache_ubfc_faces.py:132` / `cache_mcd_real_videos.py:187` save **un-bandpassed** `zone_*` float32 RGB arrays in `.npz`! That is good news for Path A, **provided** the cached `.npz` files still exist on the team's Round 1 machine/drive. Note: `ingest_organizer_clinical.py:210` deleted temp videos after caching, so raw-video C1/C4/C5/C7 tests will need re-access to raw videos (or Drive links) for Sri Ramachandra, plus raw UBFC-1/2 & MCD-rPPG.

**Small-N capacity trigger (§4):** Because we cannot yet verify how many **unique subjects have real, non-imputed, non-constant SpO₂ labels** (`UBFC-1` alone has only 8 subjects!), Round 2 architecture MUST branch explicitly on `N_spo2_real` once data is audited (see `docs/round2_architecture.md §2.3`): if `< 30` unique labelled subjects, use **calibrated Path A + low-capacity 1-D temporal-conv refinement** instead of a Transformer + cross-attention.

**Von Luschan → Fitzpatrick mapping (to cross-check with ITA):** Standard mapping (per dermatology literature & Chardon et al. ITA thresholds used in `ita.py:11-17`): VL `1–5` → I (`ITA > 55°`), `6–10` → II (`41°–55°`), `11–15` → III (`28°–41°`), `16–21` → IV (`10°–28°`), `22–28` → V (`−30°–10°`), `29–36` → VI (`< −30°`). Must verify exact scale used in Sri Ramachandra metadata before applying!

---

## 7. Official PDF vs. Brief Conflicts & Ambiguities

Per standing rule, **`2027-SP-Cup-Official-Document-FaceVitals.pdf` is the source of truth.**

| # | Topic | Official PDF | Brief / Round 1 | Action / Question for Organizers |
|---|---|---|---|---|
| 1 | **Directory structure** | p. 11 lists **4** folders (`/Round1_Baseline/`, `/Round2_HR_SpO2/`, `/Round3_Constrained/`, `/Round4_FullSystem_Clinical/`) for a 3-round contest | Brief §9 specifies `/Round2_HR_SpO2/` | Use `/Round2_HR_SpO2/`; ask organizers to confirm |
| 2 | **Processing script language** | p. 10 Round 1: `process_round1.m – MATLAB/Python script`; p. 11 Round 2: `process_round2.m – Processing script` (omits `/Python`) | Brief §9: thin MATLAB wrapper + Python core | Provide thin `process_round2.m` wrapper calling Python; confirm Python-backed wrapper is accepted |
| 3 | **Round 2 `.mat` variable schema** | p. 11 says 6 vars extended with SpO₂ reference & output channels, **no exact column/struct names specified** | Brief §9 leaves names open | Use backward-compatible structs (`reference_signal.{hr_bpm, spo2_pct}`, `processed_signal.{hr_bpm, spo2_pct, ...}`) and confirm |
| 4 | **C1 simulation recipe** | p. 4 lists `im2double` gain, `imnoise(I,'poisson')`, or gain + `imnoise(I,'gaussian',0,var)` | Brief §4: gain + Poisson/Gaussian; Round 1 uses physical `phi_full_well=5000 e⁻` | Mirror PDF recipe explicitly (labelled *emulated*) + keep physical shot-noise variant as sensitivity test |
| 5 | **C4 / Task 1 baseline resolution** | p. 5 & 7 set baseline = **1280×720 HD**, ≥ 30 fps, ≥ 5 Mbps; VGA ≤ 640×480, QVGA ≤ 320×240 | Public UBFC/MCD datasets are **640×480 VGA** | Report native `640×480` as dataset baseline AND `320×240` QVGA stress; note HD unavailable publicly |
| 6 | **C5 codec** | p. 6 says MATLAB `VideoWriter` `'MPEG-4'` (H.264/MP4), ≤ 500 kbps, ≤ 10 fps | OpenCV `mp4v` is MPEG-4 Part 2, not H.264 | Install `ffmpeg` (`libx264`) for ≤ 500 kbps H.264 parity |
| 7 | **C6 age band** | p. 6 specifies **60–70+ years** | Round 1 (`evaluate_c1_c7_official.py:52`) pooled **age ≥ 55** | Report `60–70+` (primary) and `55–59` separately |
| 8 | **Camera distance** | p. 7 text: **40–60 cm**; p. 9 Fig. 1 diagram: **95 cm** | Round 1 hardcoded `"50cm"` | Record actual/unknown honestly; ask if self-collecting |
| 9 | **Final-round criteria count** | p. 13 text: *"six equally weighted criteria... scored on the five criteria"*; p. 14 table lists **6** | Brief §1 covers all 6 | Follow p. 14 table (6 criteria) |
| 10 | **Fairness tolerance** | p. 4: *"per-type error must not deviate beyond a pre-specified tolerance from the population mean"* (no number given) | Brief §1 suggests `25%` of pooled MAE | Freeze `≤ 25%` relative (with absolute floor) in Phase 1 before any test run |
| 11 | **HR range** | p. 7: `0.7–3 Hz` (`42–180 BPM`) | Round 1 bins `40–180 BPM`, `hr_pred` `[42, 180]`, preprocess BP `[0.65, 3.2 Hz]` | Clip final HR to `[42, 180]` (widen if data exceeds) |
| 12 | **Annexure 1 numbering & MCD-rPPG** | p. 17 jumps S.No `1` → `4` (rows 2–3 absent); omits MCD-rPPG | Round 1 trained heavily on MCD-rPPG (`1,754` rec) | Document MCD-rPPG licensing/citation explicitly alongside Annexure 1 |
| 13 | **Deadlines & IP notice** | p. 15: **Round 2 due 16 Jan 2027** (26 days away); results 21 Jan; finalists 9 Feb; ICASSP 16–21 May 2027. p. 18: *submitted work may be made available to MathWorks for commercial use* | Brief §12 matches 16 Jan target | Confirm portal cut-off time/timezone; flag MathWorks clause to team/supervisor |
| 14 | **Email rule** | p. 16: **`sp-competitions@listserv.ieee.org` MUST be copied on ALL competition emails** | — | Enforce in all organizer inquiries |
| 15 | **`round1/` folder name** | — | Brief §11 says `round1/` untouched | Round 1 lives at repo root; protect full root tree SHA |

---

## 8. Competitor Round 1 Repo Audit

| Repo | Relevance | Key Findings (from repo files) |
|---|---|---|
| **`prathamg007/SPCUP2027`** (*ChromaPulse*, Team 28923, IIT Kanpur) | **Direct Round 1 HR competitor** (very strong) | Separable FactorizePhys (**6,217 params/net × 6 seeds = 37,302 total**, 0.46 GFLOPs/chunk, CPU-only RTF 0.93–0.96 on 4 Xeon threads), MediaPipe 478-point mesh, 10 Hz uniform resampling, 8 skin ROIs, Viterbi HR decoding. Trained on **MCD-rPPG only** (420/90/90 seed 0). **UBFC (42 subj, cross-dataset): 1.50 BPM baseline, 2.82 C1, 1.50 C4, 2.64 C5, 1.80 C7, 2.15 C3**; **MCD test (90 subj): 1.43 BPM baseline, 2.90 C1, 2.44 C5, 1.92 C7, 2.82 C3**. Uses real `ffmpeg` H.264/HEVC/AV1/VP9 video degradations + SHA-256 manifests. **No SpO₂ or clinical hospital data in Round 1.** |
| **`AKIBcoderbai/SpectralWizards`** | Phase 0 starter kit only | Synthetic RGB-trace generator + GREEN/POS/CHROM/PCA-1 + 4 unit tests. Explicitly states no real video pipeline, no neural model, no SpO₂/BP. |
| **`Exit0Hero/EdgeVitals`** | Wellness app (not validated SPC submission) | TypeScript Expo/Fastify/Postgres app. Explicitly not clinically validated; camera SpO₂ is opt-in experimental (Bal 2015 `101.6 − 5.834·R`), off by default. Notes independent benchmark of Bal 2015 gives `1.84` pts overall error and `4.48` pts below 95% SpO₂ — reinforces not trusting textbook RoR constants! |
| `NVIDIA-ISAAC-ROS/isaac_ros_sipl_camera` | Unrelated | Jetson ROS 2 SIPL C++ camera driver. |
| `ash29032006/ASHWIN-HARISH` | Unrelated | Personal React/Three.js developer portfolio (`autophysml.png` image only, no rPPG code). |
| `SheikhGalib/TailorTorch-Track2-ADD2026` | Unrelated | Audio deepfake detection (ADD 2026 Track 2). |

**Strategic takeaway:** `ChromaPulse` beats Round 1's reported raw-video efficiency (235× fewer params) and clean/single-constraint lab HR accuracy, with **real video-level degradations**. Our decisive Round 2 edge is **(1) clinical Sri Ramachandra + multi-ethnic `rppg_biases` hospital generalization**, **(2) genuine, leakage-free, skill-positive joint HR + SpO₂**, and **(3) closing the Round 1 tensor-vs-raw-video evaluation gap** while staying compact (`< 2.5×` single-fold / `<< 1.1×` ensemble).
