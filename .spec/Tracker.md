# Milestone & Verification Tracker
## FaceVitals (`OmniPhysNet v5.3`) — IEEE SP Cup 2027

---

## Completed Round 1 Milestones

- [x] **Preprocessing Front-End (`src/preprocessing/`):** Target-locked Kalman + upper-face Re-ID 7-zone tracker (`face_tracker.py`), luminance-only LC-MSR (`retinex.py`), glare-filtered CIE Lab ITA conditioning (`ita.py`), subject-relative cheek mask gate (`occlusion.py`), and C1–C7 degradation utilities (`degradation.py`).
- [x] **Classical & Hybrid Baselines (`src/classical/`):** POS, CHROM, LGI, and PBV projections paired with 4th-order SOS Butterworth filtering, 10 fps GOP notch filter, Lomb-Scargle/Welch harmonic comb estimator, CRLB floor (`src/evaluation/crlb.py`), confidence-gated router, and Viterbi smoothing.
- [x] **Dataset Caching & Subject-Disjoint Splits (`scripts/`):** Cached 2,076 real multi-domain recordings across Sri Ramachandra Hospital (192), UBFC-rPPG (42), AiPEX `rppg_biases` (88), and `MCD-rPPG` (1,754), partitioned into 1,983 training recordings and 93 subject-disjoint held-out test recordings (`0` overlap).
- [x] **`OmniPhysNet` Architecture Iterations (`v2.1 -> v5.3`):**
  - `v2.1`: 71-bin Continuous-Time ZOH SSM + TCN baseline.
  - `v3.1`: Upgraded to 141-bin (1 BPM) spectral head, per-zone CHROM without cross-zone median cancellation, and octave suppression (`lambda_octave=0.35`).
  - `v4.0 / v4.1`: Added closed-form linear detrending and differentiable zero-phase `[0.72, 3.10 Hz]` cardiac bandpass inside `project_wave_log_psd`, reducing low-frequency `1/f` PSD bleed.
  - `v5.0 / v5.1 / v5.2`: Scaled real extreme-HR training to 1,983 recordings, added spectral prior suppression (`prior_scale=0.20–0.25`), 5-band inverse-density HR weighting, and EMA checkpoints.
  - **`v5.3` (Current 30-Fold Ensemble):** Combines `v3.1 + v3.3 + v4.0 + v5.0 + v5.1 + v5.2` (5 folds each) via inverse-variance and negative-entropy decoding (`9.29 BPM` C1–C7 held-out clinical mean, `1.72 BPM` held-out UBFC, `5.52 BPM` held-out MCD+Bias, `0.05 BPM` held-out fairness gap).
- [x] **Submission Deliverables & Verification:** Generated schema-verified `Round1_Baseline_None.mat`, companion CSVs/MP4s, IEEE PDF technical report, and `results/IEEE_SPC_2027_FemtoSecSazz_Round1_Submission.zip` alongside `14/14` passing `pytest` tests.

---

## Upcoming Phases

- [ ] **Round 2 (`SpO2`):** Train joint HR + SpO₂ heads with `DifferentiableKubelkaMunkPrior` and Fitzpatrick fairness regularization.
- [ ] **Round 3 (`BP` & Edge):** Activate `DifferentiableWindkesselPrior` blood pressure estimation and embedded edge profiling via `TraceSpaceStudent`.
