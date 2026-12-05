# Technical Specification
## FaceVitals (`OmniPhysNet v5.3`) — Runtime Stack, Models & Loss Suite

---

## 1. Runtime & Deployment Stack

| Layer | Python Pipeline (`src/`, `scripts/`) | MATLAB Parity (`process_round1.m`) |
| :--- | :--- | :--- |
| **Deep Learning** | PyTorch (`OmniPhysNet` 30-fold ensemble, `292,379` params/fold) | — |
| **Computer Vision** | OpenCV (YuNet / Haar fallback, 6-state Kalman filter, upper-face Re-ID) | `vision.CascadeObjectDetector` + temporal smoothing |
| **Signal Processing** | SciPy (`sosfilt`, `sosfiltfilt`, Welch/Lomb-Scargle PSD, `iirnotch`) | `butter`, `filtfilt`, `pwelch` |
| **Colorimetry & Optics** | CIE $L^*a^*b^*$ ITA, luminance LC-MSR, differentiable Kubelka–Munk & Windkessel priors | Mean ROI RGB traces + dynamic scene lux estimate |
| **Serialization** | `scipy.io.savemat`, Pandas CSV, OpenCV MP4 (`SubmissionMATExporter`) | `save(..., '-v7.3')`, `readtable`, `VideoReader` |

---

## 2. Core Modules (`src/`)

| Module Path | Responsibility | Interface |
| :--- | :--- | :--- |
| `src/preprocessing/retinex.py` | Lux-conditioned luminance MSR preserving R:G:B ratios above and below 50 lux | `adapt_illumination(img_rgb, lux_est)` |
| `src/preprocessing/ita.py` | Glare-filtered CIE Lab ITA computation, vitiligo heterogeneity $\sigma_{\text{ITA}}$, and $e_{\text{ITA}}$ | `compute_conditioning(roi_rgb)` |
| `src/preprocessing/face_tracker.py` | Kalman + upper-face Re-ID target lock across 7 anatomical facial zones | `track_and_extract(frame_rgb)` |
| `src/preprocessing/occlusion.py` | Subject-relative CIE Lab visibility gating and C7 lower-face cheek zeroing | `compute_dynamic_attention(rois)` |
| `src/models/omniphys.py` | 7-zone Cross-Zone Vascular Transformer + CHROM + causal TCN + ZOH SSM + 141-bin Spectral-Harmonic head | `OmniPhysNet`, `load_best_ensemble`, `predict_ensemble_batch` |
| `src/models/trace_student.py` | Streaming causal TCN, `ContinuousTimeDiagonalSSM` ($O(\log T)$ scan / $O(1)$ step), `TraceSpaceStudent` | `TraceSpaceStudent`, `ContinuousTimeDiagonalSSM` |
| `src/models/biophysical_optics.py` | Differentiable Kubelka–Munk SpO₂ and 2-element Windkessel BP priors | `DifferentiableKubelkaMunkPrior`, `DifferentiableWindkesselPrior` |
| `src/classical/harmonic_estimator.py` | Welch/Lomb-Scargle harmonic comb HR estimator, Viterbi smoother, and SQI confidence router | `HarmonicCombEstimator`, `ConfidenceGatedRouter` |
| `src/evaluation/crlb.py` | Instantaneous Fisher Cramér–Rao Lower Bound variance floor | `CRLBFeasibilityCalculator`, `CRLBVarianceFloor` |

---

## 3. Training Loss Formulation (`OmniPhysComprehensiveLoss`)

The training objective combines waveform, frequency-domain, physical, and calibration terms:
- **Waveform Correlation:** Lag-tolerant negative Pearson correlation (`has_real_wave`-masked so unsupervised clinical recordings do not force contact-PPG phase).
- **Multi-Head Spectral & Direct HR:** Soft Gaussian KL divergence on `spec_logits`, `bin_logits`, and `wave_logits` over 141 BPM bins (`1.0 BPM` resolution), octave-suppression penalty at $0.5f$ / $2f$, plus Smooth-L1 direct and fused HR losses.
- **Physics & Fairness Regularizers:** Harmonic oscillator ODE residual, cardiac bandpass energy concentration, spectral entropy, head-motion decorrelation, inter-stratum Fitzpatrick variance regularization, and CRLB-floored Gaussian heteroscedastic NLL.

---

## 4. Literature Basis

1. W. Wang, A. C. den Brinker, S. Stuijk, and G. de Haan, *"Algorithmic Principles of Remote PPG,"* IEEE Trans. Biomed. Eng., 2017 (POS).
2. G. de Haan and V. Jeanne, *"Robust Pulse Rate From Chrominance-Based rPPG,"* IEEE Trans. Biomed. Eng., 2013 (CHROM).
3. S. M. Kay, *"Fundamentals of Statistical Signal Processing: Estimation Theory,"* 1993 (sinusoidal frequency CRLB).
4. A. Gu and T. Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces,"* arXiv:2312.00752, 2023 (ZOH state discretization).
