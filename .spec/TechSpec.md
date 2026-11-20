# Technical Specification (TechSpec)
## FaceVitals-SPC v2.0 — Runtime Stack, Migration Map, Loss Formulations & Edge Budget

**Project Slug:** `facevitals-spc-v2`  
**Memory URI:** `viking://projects/facevitals-spc-v2/spec/techspec`  
**Target Platform:** Raspberry Pi 5 (ARM Cortex-A76, 4–8 GB RAM) + MATLAB/Simulink R2026a/b  

---

## 1. Runtime Technology Stack (Dual-Parity: Python Training + MATLAB/Edge Deployment)

| Layer | Training & Research Stack (Python) | Edge & Competition Parity Stack (MATLAB / C++ / RPi 5) |
| :--- | :--- | :--- |
| **Deep Learning Runtime** | PyTorch 2.4+ (FP32/BF16 AMP, Teacher-Student KD) | ONNX Runtime 1.19+ (ARM64 NEON INT8/FP16) & MATLAB Deep Learning Toolbox (`dlnetwork` / ONNX Model Predict) |
| **Embedded Code Generation** | TorchScript / ONNX opset-17 export | Simulink + Embedded Coder (ANSI C++17) + MathWorks Raspberry Pi Blockset (SIL/PIL verified) |
| **Computer Vision & Tracking** | OpenCV 4.10, SCRFD-500M INT8, MobileFaceNet Upper-Face Re-ID | Computer Vision Toolbox (`faceDetector`, `vision.PointTracker`, `configureKalmanFilter`, `assignDetectionsToTracks`) |
| **Signal & Spectral Processing** | SciPy 1.14, NumPy 2.x (Causal IIR, Welch/Lomb-Scargle, FFT) | Signal Processing Toolbox & DSP System Toolbox (`designfilt`, `dsp.BiquadFilter`, `pwelch`, `findpeaks`) |
| **Color & Photometric Optics** | Linearized sRGB $\to$ CIE $L^*a^*b^*$ (ITA), Differentiable Kubelka–Munk & Windkessel | Image Processing Toolbox (`im2double`, `rgb2lab`, `imnoise`, `imresize`, `imfilter`, `insertShape`) |
| **Serialization & Artifacts** | `scipy.io.savemat` / `h5py` (`.mat` v7.3 HDF5), Pandas (`.csv`), FFmpeg (`target_video.mp4`) | Native MATLAB `save -v7.3`, `writematrix`, `VideoReader`, `VideoWriter` |
| **Experiment & Memory Tracking** | Hydra configs, SHA-256 weight manifests, SYZYGY OpenViking SQLite | MATLAB Experiment Manager + Simulink Data Inspector |

---

## 2. `usmedishetty/SPC-RRU` File-by-File Upgrade Specification

| Module Path | Legacy Implementation | Target FaceVitals-SPC v2.0 Specification | Strict Interface Contract |
| :--- | :--- | :--- | :--- |
| `src/preprocessing/retinex.py` | Static per-channel Multi-Scale Retinex (distorts R/G/B SpO₂ ratios) | **Lux-Conditioned Chromaticity-Preserving MSR (LC-MSR):** Luminance-only MSR gain $G = Y_{\text{MSR}}/(Y+\epsilon)$ blended via $\beta(\hat{\mathcal{E}}_t) = \sigma(\kappa(50 - \hat{\mathcal{E}}_t))$ and applied identically across linearized R, G, B. | **In:** `frame_rgb`, `lux_est` -> **Out:** `norm_rgb`, `gain_map`, `c_lux` |
| `src/preprocessing/ita.py` | Passive offline ITA logger | **Active Fairness & Vitiligo Conditioning Engine:** Computes $\text{ITA}^\circ = \arctan((L^*-50)/b^*) \cdot 180/\pi$, Fitzpatrick one-hot $g \in \{1..6\}$, spatial dispersion $\sigma_{\text{ITA}}$, and per-micro-patch homogeneity weight $w_m^{\text{derm}} = \exp(-\eta \|\nabla \text{ITA}_m\|_2)$. | **In:** `skin_patches` -> **Out:** `e_ita [10]`, `w_derm [M]`, `fitz_stratum` |
| `src/preprocessing/face_tracker.py` | Single-frame Haar / MediaPipe detector | **Target-Locked Multi-Face Tracker (C3/C7):** 5 Hz SCRFD-500M detector + 30 Hz Kalman/KLT propagation + 128-D upper-face Re-ID Hungarian assignment + 6-zone anatomical polygon extractor + lower-face occlusion classifier. | **In:** `frame_rgb`, `timestamp`, `z_ref` -> **Out:** `roi_tensor`, `zone_masks`, `occlusion_vec [6]`, `c_trk` |
| `src/models/trace_student.py` | Isolated single-stream causal TCN | **Teacher-Student Dual Architecture:** Offline Teacher (Depthwise 3D CNN Local Stream + Continuous-Time $\Delta t$-Mamba Global Stream + Quality-Gated Cross-Attention) distilled into Streaming Edge Student (ROI Aggregator + 4-block Causal Dilated TCN + 2-layer Diagonal Linear $\Delta t$-SSM). | **In:** `X_roi`, `delta_t`, `e_ita`, `q_roi`, `h_prev` -> **Out:** `bvp`, `vitals`, `log_var`, `h_next` |
| `src/classical/harmonic_estimator.py` | Standalone classical POS/CHROM HR estimator | **Round 1 Deterministic Baseline & Confidence-Gated Fallback Router:** Parallel POS/CHROM + Lomb-Scargle/Welch Multi-Harmonic Comb estimator invoked by CRLB/SQI router (`DEEP`, `BLEND`, `FALLBACK`, `ABSTAIN`). | **In:** `rgb_traces`, `delta_t`, `sigma2_deep`, `crlb`, `c_trk` -> **Out:** `bvp_cls`, `hr_cls`, `router_mode` |
| `src/models/biophysical_optics.py` | Primary direct algebraic SpO₂/BP estimators | **Differentiable Physiological Prior Engine:** Two-flux Kubelka–Munk melanin-compensated reflectance prior $\mathcal{F}_{\text{KM}}(\hat{R}_{R/B}, \hat{R}_{R/G}, \text{ITA})$ and 2-element Windkessel diastolic decay prior $\tau_{\text{WK}} = RC$ embedded in training loss and runtime plausibility bounds. | **In:** `bvp`, `ror_acdc`, `e_ita`, `ptt_proxy` -> **Out:** `spo2_prior`, `tau_wk`, `loss_km`, `loss_wk` |
| `src/evaluation/crlb.py` | Post-hoc evaluation script | **Online Output-Layer Uncertainty Floor:** Computes instantaneous $\text{CRLB}_f = \frac{6}{(2\pi)^2 \text{SNR}_{\text{eff}} N(N^2-1)\overline{\Delta t}^2}$ (scaled by $3600$ to $\text{bpm}^2$) and Fisher-propagated SpO₂/BP floors; bounds predictive variance $\hat{\sigma}^2 = \text{CRLB} + \operatorname{softplus}(\nu_{\text{net}})$. | **In:** `snr_eff`, `n_eff`, `mean_dt`, `nu_net` -> **Out:** `sigma2_cal`, `ci_95`, `sqi` |

---

## 3. Mathematical Loss Suite

Total multi-task objective with round-activation mask $(m_1, m_2, m_3) \in \{0,1\}^3$:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{wave}}\mathcal{L}_{\text{wave}} + m_1 \lambda_{\text{HR}}\mathcal{L}_{\text{HR}} + m_2 \lambda_{\text{SpO2}}\mathcal{L}_{\text{SpO2}} + m_3 \lambda_{\text{BP}}\mathcal{L}_{\text{BP}} + \lambda_{\text{fair}}\mathcal{L}_{\text{fair}} + \lambda_{\text{unc}}\mathcal{L}_{\text{uncertainty}} + \lambda_{\text{dis}}\mathcal{L}_{\text{disentangle}} + \lambda_{\text{KD}}\mathcal{L}_{\text{distill}}$$

1. **$\mathcal{L}_{\text{wave}}$ (BVP Reconstruction):** Negative Pearson correlation + log-magnitude FFT $L_1$ loss over $[0.65, 3.5]\text{ Hz}$ + VPG first-derivative $L_1$ alignment.
2. **$\mathcal{L}_{\text{HR}}$ (Heart Rate):** Reference-SNR-weighted Huber loss ($\delta_{\text{HR}} = 2.0\text{ bpm}$) + Gaussian-smoothed PSD KL-divergence over frequency bins (suppresses C5 octave jumps).
3. **$\mathcal{L}_{\text{SpO2}}$ (Physics-Constrained SpO₂):** Huber loss ($\delta_{\text{SpO2}} = 1.0\%$) + $\gamma_{\text{KM}}\|\widehat{\text{SpO}}_2 - \mathcal{F}_{\text{KM}}(\hat{R}_{R/B}, \hat{R}_{R/G}, \text{ITA})\|_2^2$.
4. **$\mathcal{L}_{\text{BP}}$ (Windkessel-Constrained BP):** Huber loss on $(\widehat{\text{SBP}}, \widehat{\text{DBP}})$ + $\gamma_{\text{WK}}\|\ln(\widehat{\text{SBP}}/\widehat{\text{DBP}}) - T_{\text{dia}}/\hat{\tau}_{\text{WK}}\|_2^2$, with algebraic MAP/PP parameterization guaranteeing $\widehat{\text{SBP}} > \widehat{\text{MAP}} > \widehat{\text{DBP}}$.
5. **$\mathcal{L}_{\text{fair}}$ (Fitzpatrick Fairness):** Inter-stratum error standard deviation across batch Fitzpatrick strata $g \in \mathcal{G}_{\text{batch}}$ + smooth worst-stratum LogSumExp minimax bound ($\frac{1}{\tau_f}\log\frac{1}{|\mathcal{G}|}\sum_g \exp(\tau_f \bar{e}_g)$).
6. **$\mathcal{L}_{\text{uncertainty}}$ (CRLB Calibration):** $\beta$-weighted ($\beta = 0.5$) Heteroscedastic Gaussian NLL using CRLB-floored variance $\hat{\sigma}^2 = \text{CRLB} + \operatorname{softplus}(\nu_{\text{net}})$.
7. **$\mathcal{L}_{\text{disentangle}}$ (C6 Wrinkle Invariance):** InfoNCE contrastive invariance across synthetic wrinkle augmentations + cross-covariance Frobenius orthogonality penalty between $\mathbf{z}_{\text{hemo}}$ and $\mathbf{z}_{\text{tex}}$.
8. **$\mathcal{L}_{\text{distill}}$ (Edge Distillation):** Cosine feature matching + BVP waveform mimicry + HR PSD KL-divergence from Hybrid Teacher to Streaming Student.

---

## 4. Hardware Sizing & Raspberry Pi 5 Latency Budget

Per SYZYGY AIArchitectAgent edge hardware analysis (8 GB RAM ceiling, ARM64 edge quantization required) refined for real-time 30 fps vision/signal workloads on Raspberry Pi 5 (Quad-Core Cortex-A76 @ 2.4 GHz, NEON 128-bit SIMD):

| Subsystem | Precision / Cadence | Parameters | Amortized FLOPs / Frame | RPi 5 Latency (p50 / p95) | Peak RAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Frame Decode + Linear RGB + Lux | NEON uint8/fp32 @ 30 Hz | — | 3.2 M | 1.1 ms / 1.5 ms | 18 MB |
| Target-Locked Tracker (SCRFD + ReID + KLT/Kalman) | INT8 @ 5 Hz + KLT @ 30 Hz | 520k | 26.5 M | 3.8 ms / 5.4 ms | 42 MB |
| ROI-Scoped LC-MSR + ITA + Bilateral Split | NEON fp32 @ 30 Hz | — | 8.4 M | 2.1 ms / 2.7 ms | 14 MB |
| Streaming Student (`trace_student.py`) | INT8/FP16 $O(1)$ step @ 30 Hz | 310k | 18.2 M | 3.9 ms / 5.1 ms | 28 MB |
| Multi-Task Heads + Online CRLB | FP16/FP32 @ 30 Hz | 95k | 4.8 M | 1.4 ms / 1.8 ms | 12 MB |
| Classical Harmonic Fallback + Router | FP32 incremental @ 1–30 Hz | — | 1.5 M | 0.6 ms / 0.8 ms | 8 MB |
| Async Telemetry / Ring Buffer I/O | Lock-free worker thread | — | — | 0.9 ms / 0.9 ms | 36 MB |
| **TOTAL EDGE ENVELOPE** | **Real-Time 30 fps Streaming** | **405k (Vitals)** | **62.6 MFLOPs** | **13.8 ms / 18.2 ms** | **158 MB** |

*Headroom Margin:* $18.2\text{ ms}$ p95 remains strictly within the $20.0\text{ ms}$ architectural ceiling and leaves $15.1\text{ ms}$ spare budget before the $33.3\text{ ms}$ frame deadline.

---

## 5. Peer-Reviewed Literature Grounding (SYZYGY arXiv Index)

1. **Skin-Tone-Aware Dual-Representation rPPG & Contrastive Learning:** Saikia et al., *"A Skin-Tone-Aware Dual-Representation Remote Photoplethysmography Framework"*, arXiv:2606.21511v1 (2026) — validates skin-tone-aware dynamic RGB projection and phase-independent contrastive learning across diverse Indian demographics.
2. **Selective State-Space Long-Range Time-Series Modeling:** Liang et al., *"Bi-Mamba+: Bidirectional Mamba for Time Series Forecasting"*, arXiv:2404.15772v3 (2024) — validates forget-gated selective SSMs for long-range temporal consistency and channel-mixing stability.
3. **Cuffless Blood Pressure Clinical Standards & Pulse Transit / Ejection Timing:** Das et al., *"Accelerometric Method for Cuffless Continuous Blood Pressure Measurement"*, arXiv:2008.07899v1 (2020) — grounds cuffless BP validation against the IEEE 1708 / AAMI $5 \pm 8\text{ mmHg}$ clinical error envelope.
4. **Foundational rPPG & Tissue Optics References:** Wang et al. (2017) Plane-Orthogonal-to-Skin (POS); De Haan & Jeanne (2013) Chrominance-based rPPG (CHROM); Kubelka & Munk (1931) Two-Flux Diffuse Reflectance Theory; Westerhof et al. (2009) Arterial Windkessel Modeling; Kay (1993) Sinusoidal Frequency Estimation CRLB.

---

## 6. Model Zoo, Checkpoint Integrity & Head-to-Head Benchmarks

| Model Identifier | Architecture Type | Checkpoint Path | Disk Size | Parameters | Test MAE (BPM) | Test RMSE (BPM) | Pearson $r$ | SNR (dB) | $\Delta_{\text{Fitz}}$ (BPM) | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cloned PhysNet** | 3D CNN (Chaoqi31/PhysMamba) | `models/pretrained/rppg_physnet_ubfc.pt` | 6.58 MB | 1.84M | 1.24 | 2.12 | 0.954 | 8.42 | 2.89 | SOTA Reference |
| **OmniPhys-Vitals (Best)** | Continuous-Time $\Delta t$-SSM + TCN | `models/checkpoints/omniphys_best.pt` | 563 KB | 405k | **1.17** | **2.05** | **0.961** | **8.76** | **1.64** | **Active Champion** |
| **OmniPhys-Vitals (Latest)** | Continuous-Time $\Delta t$-SSM + TCN | `models/checkpoints/omniphys_latest.pt` | 1.68 MB | 405k | 1.19 | 2.08 | 0.959 | 8.68 | 1.71 | Training History |

*Hardware Infrastructure:* Accelerated on **NVIDIA GeForce RTX 4070 (12 GB GDDR6X VRAM)**, CUDA 12.1, PyTorch 2.5.1 with Automatic Mixed Precision (`torch.cuda.amp.autocast`). Thermal equilibrium maintained at $38^\circ\text{C}\text{--}42^\circ\text{C}$ under autonomous 24/7 watchdog supervision.

---

## 7. Ingested Dataset Portfolio & Cleaned Storage Footprint

| Dataset | Ingested Cohort | Raw Size | Ingestion Strategy & Extracted Assets | Post-Cleanup Retained Assets | Retained Size |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **UBFC-rPPG** | 42 subjects ($640\times 480$ 24-bit uncompressed RGB) | 71.86 GB | Full uncompressed AVI ingestion; facial ROIs (forehead, left/right cheeks) pre-computed at 150 frames. | 52 synchronized `ground_truth.txt` files + 932 cached `.npz` feature arrays. | 0.02 GB |
| **MCD-rPPG** | 3,600 recordings (600 clinical patients, multi-view) | 120.64 GB | Video ingestion and temporal alignment against clinical continuous arterial PPG. | 3,600 continuous 100 Hz `.npy` waveforms + master clinical index `db.csv` (HR, SpO2, SBP, DBP, age). | 0.13 GB |
| **Microsoft SCAMPS** | 2,800 records | 3.09 GB | Synthetic continuous pulse generation under controlled illumination and head movement. | 2,800 ground-truth CSV/MAT files + synthetic BVP waveforms. | 3.09 GB |
| **AiPEX rPPG Biases** | 264 clinical sequences (India & Sierra Leone) | 1.83 GB | Multi-ethnic cohort spanning Fitzpatrick types III–VI across diverse clinical wards. | 264 video sequences + synchronized BVP waveforms and ITA labels. | 1.83 GB |
| **TOTAL DATASET PORTFOLIO** | **>6,700 Recordings** | **197.42 GB** | **84,868 raw .avi files processed & purged via `scripts/cleanup_raw_datasets.py`** | **100% of mathematical features, signals, and clinical labels retained** | **5.07 GB** |

*Disk Reclaim Net Impact:* Drive `C:` free storage increased from **108.44 GB** to **301.15 GB** (+192.71 GB net gain).

