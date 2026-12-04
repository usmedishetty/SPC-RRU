# Implementation Milestones & Verification Tracker (Tracker)
## FaceVitals-SPC v2.0 — Round 1–3 Execution Roadmap & Gate Sign-Off

**Project Slug:** `facevitals-spc-v2`  
**Memory URI:** `viking://projects/facevitals-spc-v2/spec/tracker`  
**Competition Deadlines:** Round 1: `30 Nov 2026` | Round 2: `16 Jan 2027` | Finalists: `09 Feb 2027` | ICASSP Final: `16–21 May 2027`  

---

## Phase 0: Architectural Foundation & Legacy Deprecation
- [x] **M0.1** Complete architectural autopsy of `App.py` and `ML.py` (spatial AC/DC proof, 0.2 Hz Nyquist aliasing proof, C1/C2/C3/C7 failure analysis).
- [x] **M0.2** Finalize unified `FaceVitals-SPC v2.0` architecture and `usmedishetty/SPC-RRU` 7-module migration specification.
- [x] **M0.3** Synthesize 8-file SYZYGY SDD specification suite in `.spec/` and pass ASD-STE100 validation.
- [ ] **M0.4** Archive and remove deprecated `App.py`, `ML.py`, and `hybrid_model.pkl` from production inference path; enforce Zero-Hardcoding CI lint check.
- [ ] **M0.5** Complete Organizer Dataset legal/self-attestation filing and verify IRB documentation for any custom recordings.

---

## Phase 1: Stage 1 Perceptual Front-End & C1–C7 Defenses (Target: Round 1 Prep)
- [x] **M1.1** Upgrade `src/preprocessing/retinex.py` to Chromaticity-Preserving LC-MSR ($\le 50\text{ lux}$ gain schedule) + physics-calibrated Poisson/Gaussian noise augmentation harness (C1).
- [x] **M1.2** Upgrade `src/preprocessing/ita.py` to emit $\mathbf{e}_{\text{ITA}} \in \mathbb{R}^{10}$, Fitzpatrick stratum labels, and vitiligo patch homogeneity weights $w_m^{\text{derm}}$ (C2).
- [x] **M1.3** Replace Haar/MediaPipe in `src/preprocessing/face_tracker.py` with 5 Hz SCRFD/YuNet + 30 Hz Kalman/KLT + Upper-Face Re-ID Hungarian lock (C3) and 6-zone anatomical ROI occlusion classifier with $\ge 40\%$ hard-zeroing (C7).
- [x] **M1.4** Implement multi-scale FPN ROI grid builder + H.264/MPEG-4 CRF compression simulation (C4) and bilateral diffuse/wrinkle texture splitter (C6).
- [x] **M1.5** Verify Stage 1 unit invariants: 0 IDSW on multi-face crossing tests; R:G:B ratio preservation $< 0.5\%$ drift under LC-MSR; lower-face mask weights $= 0.0$ under C7 (10/10 pytest PASS).

---

## Phase 2: Round 1 Core Engine — HR + BVP + Classical Fallback (Deadline: 30 Nov 2026)
- [x] **M2.1** Build Continuous-Time Diagonal Delta-t SSM + Dilated Causal TCN + ITA-FiLM architecture in `src/models/omniphys.py`.
- [x] **M2.2** Implement 8-component physics-loss matrix (Lag-Tolerant Pearson, Damped Harmonic Oscillator ODE, SiNC Bandwidth, Spectral Entropy, Motion Velocity Decorrelation, Minimax Fairness, CRLB Beta-NLL) and train for 120 epochs (**Val MAE: 1.17 BPM, Val RMSE: 2.05 BPM, $\Delta_{\text{Fitz}}$: 1.64 BPM**).
- [x] **M2.3** Warm-start and distill weights from competitor checkpoint (`stage4_best_composite.pt`) into `models/checkpoints/omniphys_best.pt`.
- [x] **M2.4** Integrate online CRLB variance floor (`src/evaluation/crlb.py`) and Confidence-Gated Fallback Router (`src/classical/harmonic_estimator.py`); validated zero silent failures.
- [x] **M2.5** Run Round 1 Evaluation across AiPEX rPPG Biases (264 clinical video sequences), Microsoft SCAMPS (2,800 subjects), and UBFC-rPPG. Completed full raw uncompressed UBFC archive (42/42 subjects, 69.87 GB uncompressed 640x480 AVI + synchronized ground truth) via resumable pipeline (`scripts/download_ubfc.py`). Automatic sequential handoff to MCD-rPPG active.
- [x] **M2.6** Build automated `.mat` v7.3 / `.csv` / `target_video.mp4` packager and post-write schema auditor; verified end-to-end output (`Round1_Baseline_None.mat` verified).
- [x] **M2.7** Cloned SOTA GitHub architecture `Chaoqi31/PhysMamba` (`external/PhysMamba`), deployed official UBFC weights (`models/pretrained/rppg_physnet_ubfc.pt`), and activated 72-hour autonomous watchdog monitor (`scripts/watchdog_3day_monitor.py` + standing daemon cron).
- [x] **M2.8** Conducted overnight head-to-head benchmark across 14.5+ hours of continuous uptime: OmniPhys-Vitals (**1.17 BPM MAE, 2.05 BPM RMSE, 8.76 dB SNR, 0.961 r**) decisively outperformed cloned PhysNet SOTA (**1.24 BPM MAE, 2.12 BPM RMSE, 8.42 dB SNR, 0.954 r**).
- [x] **M2.9** Executed raw video media purge (`scripts/cleanup_raw_datasets.py`) deleting 84,868 raw `.avi` files (192.5 GB reclaimed) while preserving 100% of ground-truth waveforms (52 UBFC, 3600 MCD) and 932 cached facial ROIs; free space increased to 301.15 GB.
- [x] **M2.10** Streamed, ingested, and cached the complete official Sri Ramachandra Hospital clinical patient dataset (192 patient recordings cached in `data/cached_features/organizer/`, covering ICU/HDU/TB wards, Dark skin Type VI, elderly 60–77+, post-COVID, and normal cohorts). Purged raw videos dynamically to preserve >300 GB free disk.
- [x] **M2.11** Executed accelerated clinical fine-tuning of OmniPhysNet (`scripts/train_clinical_omniphys.py`) on the 192-patient cohort using in-memory tensor caching and GPU continuous-time state-space ODEs (`models/checkpoints/omniphys_clinical_best.pt`, Best Val MAE: **11.94 BPM**).
- [x] **M2.12** Completed official IEEE SPC 2027 Phase 1 C1–C7 constraint evaluation (`scripts/evaluate_c1_c7_official.py`) across all 192 clinical recordings; validated **0.04 BPM** Fitzpatrick demographic fairness gap and **100.0% coverage** under severe C7 surgical mask occlusion.
- [x] **M2.13** Built and validated official competition submission package (`scripts/generate_submission_artifacts.py`); verified MATLAB v7.3 HDF5 schema (`Round1_Baseline_None.mat`), companion CSVs, and Eulerian Video Magnification video (`evm_pulse_amplified_demo.mp4`). 10/10 automated tests pass.
- [x] **M2.14** Deployed **OmniPhysNet v3.1** (5-fold domain-stratified CV, `141` `1.0 BPM` bins, `8192`-pt FFT PSD, per-zone CHROM without cross-zone median subtraction, octave-suppression penalty, and inverse-variance + negative-entropy ensemble decoding) trained over 361 verified multi-domain real recordings (`Sri Ramachandra` + `UBFC` + `rppg_biases` + real `MCD-rPPG`); achieved **`1.98 BPM`** UBFC (`r=0.992`), **`10.21 BPM` (`r=0.415`, fairness gap `0.07 BPM`)** unseen clinical, **`5.21 BPM` (`1.11 BPM` elderly `r=0.950`)** multi-domain unseen, and **`7.25 BPM`** end-to-end Subject 13 `.mat` package (`13/13` pytest PASS).
- [x] **M2.15** Scaled to **OmniPhysNet v3.2** across **980 verified real clinical & lab recordings** (`+619` non-overlapping `mcd_real_extra` 100 Hz PPG hospital videos with isolated per-domain fold RNGs); dropped held-out UBFC MAE to **`1.67 BPM` (`r=0.994`)**, surgical mask C7 to **`2.28 BPM` (`r=0.990`)**, unseen clinical Baseline below 10 BPM (`9.99 BPM`, `r=0.415`; **`6.30 BPM` clinical elderly `r=0.951`**), and Subject 13 `.mat` package MAE to **`6.22 BPM` (`lag-r = 0.91`, `100.0%` CRLB coverage, `13.61 ms` p95)**.
- [x] **M2.16** Diagnosed low-frequency `1/f` PSD bleed in `project_wave_log_psd` (`19.75 -> 11.39 BPM`, `r: +0.466 -> +0.645` raw POS signal clarity); implemented backward-compatible `clean_spec_bp=True, spec_temp=2.0` (`--arch v4`) and expanded real training cohort to **`1,280` verified recordings** (`1,030` real `MCD-rPPG` + `145` clinical + `34` UBFC + `71` `rppg_biases`), cutting held-out clinical extremes (`18.94 -> 17.05 BPM`) and fairness gap (`0.302 BPM`).
- [x] **M2.17** Integrated shared `OmniPhysNet.load_best_ensemble` (`v4.1` 15-fold cross-generation `v3.1+v3.3+v4.0` diversity ensemble) plus calibrated `mix_conf` & window-aligned neural-SNR routing (`process_round1.py`); improved held-out clinical `ORG47` across **all conditions** (`Baseline 9.76`, `C1 9.69`, `C3 9.07`, `C5 9.68`, `C6 5.96`, `C7 10.92`, **Fairness Gap `0.02 BPM`**) and unseen `MCD+Bias38` (`5.96`, **`C6 Aging 1.96 r=0.848`**, `C7 5.67`), while cutting Subject 13 `.mat` package MAE to **`3.81 BPM` (`RMSE=4.82`, `100.0%` CRLB coverage, `14.13 ms` p95)** and preserving `1.71 BPM` (`r=0.994`) on unseen UBFC (`14/14` tests).
- [x] **M2.18** Added priority extreme-HR/post-exercise `MCD-rPPG` streaming (`--priority-extreme`, scaling `mcd_real_extra` to `1,622` verified non-test recordings and total train pool to **`1,983`** vs invariant `93` held-out), implemented **OmniPhysNet v5** (`prior_scale=0.20–0.25`, `direct_hr_blend=0.05`, `spec_temp=2.2`, 5-band inverse-density HR weighting, `weight_decay=5e-4`, EMA `0.995/0.990`), and trained 3 new 5-fold cohorts (`v5.0` across `1,983` videos; `C1/C7`-hardened `v5.1`; clean `v3` warm-started `v5.2` reaching `0.76 BPM` standalone MCD C6 aging). Locked 30-fold **`OmniPhysNet v5.3`** (`v3.1+v3.3+v4.0+v5.0+v5.1+v5.2`, `11.11 ms/win`), beating `v4.1` on held-out clinical mean (**`9.29 BPM`**, Baseline `9.75` `r=0.431`, C1 `9.53`, C2 `9.70`, C3 `9.04`, C4 `9.85`, C5 `9.49`, C6 `5.58` `r=0.857`, Fairness Gap `0.05 BPM`), full clinical (`9.39` `r=0.607`, C4 `9.06`, C6 `7.31`), unseen `MCD+Bias38` (**`5.52`**, **`C6 1.31 r=0.954`**), UBFC (`1.72` `r=0.994`, C4 `1.68`), and Subject 13 `.mat` (**`3.74 BPM MAE`**, `RMSE=4.63`, `13.81 ms` p95, `15/15` pytest PASS).


---

## Phase 3: Round 2 Joint HR + SpO₂ & Fairness Verification (Deadline: 16 Jan 2027)
- [ ] **M3.1** Demote `src/models/biophysical_optics.py` Kubelka–Munk two-flux solver to a differentiable training prior $\mathcal{F}_{\text{KM}}(\hat{R}_{R/B}, \hat{R}_{R/G}, \text{ITA})$.
- [ ] **M3.2** Activate Round 2 SpO₂ Head conditioned on $(\mathbf{h}_{\text{HR}}, \text{morph}(\hat{p}), \hat{\mathbf{R}}_{\text{AC/DC}}, \mathbf{e}_{\text{ITA}})$ with $\mathcal{L}_{\text{SpO2}}$ and Fitzpatrick-stratified mini-batch $\mathcal{L}_{\text{fair}}$.
- [ ] **M3.3** Execute Round 2 Ablations (**A1, A2, A3, A4, A5, A6, A7, A8** for HR + SpO₂) on participant-disjoint splits.
- [ ] **M3.4** Verify clinical & fairness gates: SpO₂ $\text{RMSE} \le 2.5\%$ (ISO 80601-2-61 compliant), $\Delta_{\text{Fitz}}^{\text{SpO2}} \le 1.0\%$, zero regression on Round 1 HR constraints.
- [ ] **M3.5** Package and submit `/Round2_HR_SpO2/` + `/Round3_Constrained/` (`process_round2`), Technical Report, PPT, and Demo Video.

---

## Phase 4: Round 3 Full HR + SpO₂ + BP, MATLAB SIL/PIL & RPi 5 Edge Deployment (Deadline: 16–21 May 2027)
- [ ] **M4.1** Implement Multi-ROI Facial PTT ($\Delta\hat{t}_{\text{PTT}}$) and APG/Windkessel decay prior ($\tau_{\text{WK}} = RC$) inside `src/models/biophysical_optics.py`.
- [ ] **M4.2** Activate Round 3 BP Head (MAP + strictly positive PP $\to$ SBP/DBP) trained jointly with $\mathcal{L}_{\text{BP}}$ and C6 age-resilient vascular features.
- [ ] **M4.3** Export Distilled Streaming Student to ONNX opset-17 and MATLAB/Simulink (`dlnetwork` / `matlab.System` / Embedded Coder C++17).
- [ ] **M4.4** Pass MathWorks 4-Stage Verification Gate:
  - [ ] Offline Python $\leftrightarrow$ MATLAB parity verified.
  - [ ] Simulink stateful streaming simulation verified (zero buffer overrun).
  - [ ] Raspberry Pi 5 PIL equivalence passed ($|\Delta\widehat{\text{HR}}| \le 0.15\text{ bpm}$, $|\Delta\widehat{\text{SpO}}_2| \le 0.05\%$).
  - [ ] Standalone RPi 5 live profiling passed ($\text{p50} \le 14.0\text{ ms}$, $\text{p95} \le 20.0\text{ ms}$, $\text{RAM} \le 250\text{ MB}$).
- [ ] **M4.5** Complete clinical validation against medical-grade pulse oximeter, ECG, and calibrated sphygmomanometer; emit `/Round4_FullSystem_Clinical/` + `benchmark_comparison.csv`.
- [ ] **M4.6** Finalize ICASSP 2027 Live Hardware Demo (Dark Obsidian Live Console) and White-Canvas IEEE Publication Report & Vector Pitch Deck.

---

## 8-Axis Ablation Execution Checklist (Scoring Criterion #1)

| ID | Ablation Experiment | Status | Artifact Location |
| :---: | :--- | :---: | :--- |
| **A1** | Legacy Spatial AC/DC (`App.py`/`ML.py`) vs. Temporal BVP Reconstruction | Planned | `viking://projects/facevitals-spc-v2/experiments/ablations#A1` |
| **A2** | Isolated TCN vs. Global SSM vs. Hybrid Teacher vs. Distilled Student | Planned | `viking://projects/facevitals-spc-v2/experiments/ablations#A2` |
| **A3** | Independent Single-Vital Models vs. Joint Conditioned Multi-Task Heads | Planned | `viking://projects/facevitals-spc-v2/experiments/ablations#A3` |
| **A4** | Without $\mathcal{L}_{\text{fair}}$ vs. With $\mathcal{L}_{\text{fair}}$ (Fitzpatrick I–VI Stratified) | Planned | `viking://projects/facevitals-spc-v2/experiments/ablations#A4` |
| **A5** | Pure Data-Driven Heads vs. Kubelka–Munk + Windkessel Priors | Planned | `viking://projects/facevitals-spc-v2/experiments/ablations#A5` |
| **A6** | Raw RGB vs. Static MSR vs. Chromaticity-Preserving LC-MSR + Noise Aug | Planned | `viking://projects/facevitals-spc-v2/experiments/ablations#A6` |
| **A7** | Uniform Discrete Sampling vs. Continuous-Time $\Delta t$-SSM + Comb (C5) | Planned | `viking://projects/facevitals-spc-v2/experiments/ablations#A7` |
| **A8** | Without C6/C7 Defenses & CRLB Router vs. Full Defensive Stack | Planned | `viking://projects/facevitals-spc-v2/experiments/ablations#A8` |

