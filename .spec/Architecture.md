# System Architecture Specification
## FaceVitals (`OmniPhysNet v5.3`) — End-to-End Processing Topology

---

## 1. Pipeline Overview

```mermaid
flowchart LR
    IN["RGB Video Stream + dt"] --> TRK["FacialROITracker\n(Kalman + Upper-Face Re-ID, C3)"]
    TRK --> RET["RetinexDecomposer\n(Luminance LC-MSR, C1)"]
    RET --> ITA["ITASkinClassifier\n(CIE Lab ITA + sigma_ITA, C2)"]
    RET --> OCC["MaskOcclusionDetector\n(Lab Cheek Gate, C7)"]
    ITA --> C28["28-Ch 7-Zone Tensor\n([R, G, B, POS] @ 30Hz)"]
    OCC --> C28

    C28 --> CZE["CrossZoneVascularEncoder\n(+Per-Zone CHROM & CleanBP PSD)"]
    C28 --> TCN["4x Causal Depthwise TCN\n(Dilations d=1,2,4,8 + ITA-FiLM)"]
    CZE --> SUM(("+"))
    TCN --> SUM

    SUM --> SSM["2x Continuous-Time ZOH SSM\n(O(log L) Parallel Scan, C5)"]
    SSM --> ATT["FactorizedPhysAttention\n(Rank-8 Hemodynamic Filter)"]
    ATT --> BVP["Waveform Head -> BVP(t)\n& 8192-pt CleanBP FFT Logits"]
    BVP --> SPEC["SpectralHarmonicHead\n(141 1-BPM Bins + 2f/0.5f)"]
    CZE --> SPEC

    SPEC --> FUSE["Inv-Var + Neg-Entropy\n30-Fold Ensemble Fusion (v5.3)"]
    TRK --> CLS["Classical POS + Harmonic\nComb Fallback + CRLB"]
    FUSE --> RTR["ConfidenceGatedRouter\n(DEEP / BLEND / FALLBACK)"]
    CLS --> RTR
    RTR --> VIT["Viterbi Path Decoder\n(|dHR/dt| <= 8 BPM/s)"]
    VIT --> OUT["Round1_*.mat (v7.3)\n+ CSVs + MP4 Bundle"]
```

---

## 2. Core Architectural Choices

1. **7-Zone Cross-Zone Attention with Per-Zone CHROM (`CrossZoneVascularEncoder`):** Extracts `[R, G, B, POS]` and optional orthogonal CHROM per anatomical zone (`forehead`, `left_forehead`, `glabella`, `right_forehead`, `left_periocular`, `right_periocular`, `left_cheek`) without subtracting inter-zone medians, preserving weak in-phase clinical pulse amplitude while down-weighting dead/occluded zones.
2. **Clean-Bandpass PSD Projection (`project_wave_log_psd`):** `v4.0+` and `v5.x` folds apply least-squares linear detrending and zero-phase cosine-taper `[0.72, 3.10 Hz]` filtering prior to FFT projection onto 141 BPM bins (`40..180 BPM`, width `1 BPM`), removing low-frequency `1/f` drift.
3. **Continuous-Time Diagonal SSM (`ContinuousTimeDiagonalSSM`):** Discretizes diagonal state matrices via exact Zero-Order Hold (`exp(dt * A)`) using physical frame intervals `dt`, trained in $O(\log T)$ via parallel associative scan while supporting identical single-frame recurrent inference (`step()`).
4. **Anti-Leakage Mask (`cam_cond_mask`):** Zeros out biometric metadata (`[age, SBP, DBP, SpO2]`) before conditioning embeddings so HR estimates depend solely on optical cues (`[ITA, lux, fps, occlusion]`).
5. **Cross-Generation 30-Fold Ensemble (`OmniPhysNet.load_best_ensemble`):** Combines 5 folds each from `v3.1`, `v3.3`, `v4.0`, `v5.0`, `v5.1`, and `v5.2` using inverse aleatoric variance weighting and negative Shannon entropy certainty decoding.
