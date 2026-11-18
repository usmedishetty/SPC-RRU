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
- [ ] **M1.1** Upgrade `src/preprocessing/retinex.py` to Chromaticity-Preserving LC-MSR ($\le 50\text{ lux}$ gain schedule) + physics-calibrated Poisson/Gaussian noise augmentation harness (C1).
- [ ] **M1.2** Upgrade `src/preprocessing/ita.py` to emit $\mathbf{e}_{\text{ITA}} \in \mathbb{R}^{10}$, Fitzpatrick stratum labels, and vitiligo patch homogeneity weights $w_m^{\text{derm}}$ (C2).
- [ ] **M1.3** Replace Haar/MediaPipe in `src/preprocessing/face_tracker.py` with 5 Hz SCRFD-500M + 30 Hz Kalman/KLT + 128-D Upper-Face Re-ID Hungarian lock (C3) and 6-zone anatomical ROI occlusion classifier with $\ge 40\%$ hard-zeroing (C7).
- [ ] **M1.4** Implement multi-scale FPN ROI grid builder + H.264/MPEG-4 CRF compression simulation (C4) and bilateral diffuse/wrinkle texture splitter (C6).
- [ ] **M1.5** Verify Stage 1 unit invariants: 0 IDSW on multi-face crossing tests; R:G:B ratio preservation $< 0.5\%$ drift under LC-MSR; lower-face mask weights $= 0.0$ under C7.

---

## Phase 2: Round 1 Core Engine — HR + BVP + Classical Fallback (Deadline: 30 Nov 2026)
- [ ] **M2.1** Build Offline Hybrid Teacher (`3D-DSConv Local + Continuous-Time Delta-t Mamba Global + Quality-Gated Cross-Attention + Contrastive C6 Disentanglement`).
- [ ] **M2.2** Implement BVP Waveform Auxiliary Head + Round 1 HR Head trained with $\mathcal{L}_{\text{wave}} + \mathcal{L}_{\text{HR}} + \mathcal{L}_{\text{fair}} + \mathcal{L}_{\text{uncertainty}} + \mathcal{L}_{\text{disentangle}}$.
- [ ] **M2.3** Distill Teacher into Streaming Edge Student in `src/models/trace_student.py` (`4-block Causal Dilated TCN + 2-layer Diagonal Linear Delta-t SSM`).
- [ ] **M2.4** Integrate online CRLB variance floor (`src/evaluation/crlb.py`) and Confidence-Gated Fallback Router (`src/classical/harmonic_estimator.py`); calibrate $\tau_{\text{high}}, \tau_{\text{low}}$ on held-out validation fold.
- [ ] **M2.5** Run Round 1 Evaluation across UBFC-rPPG (Set 1 & 2), AiPEX rPPG Biases, and Organizer Clinical data under C1–C7 stress sweeps.
- [ ] **M2.6** Build automated `.mat` v7.3 / `.csv` / `target_video.mp4` packager and post-write schema auditor; submit `/Round1_Baseline/` (`process_round1`), Technical Report, PPT, and Demo Video.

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

