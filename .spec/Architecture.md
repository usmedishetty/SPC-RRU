# System Architecture Specification
## FaceVitals (`OmniPhysNet v5.3`) — End-to-End Processing Topology

---

## 1. Pipeline Overview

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

## 2. Core Architectural Choices

1. **7-Zone Cross-Zone Attention with Per-Zone CHROM (`CrossZoneVascularEncoder`):** Extracts `[R, G, B, POS]` and optional orthogonal CHROM per anatomical zone (`forehead`, `left_forehead`, `glabella`, `right_forehead`, `left_periocular`, `right_periocular`, `left_cheek`) without subtracting inter-zone medians, preserving weak in-phase clinical pulse amplitude while down-weighting dead/occluded zones.
2. **Clean-Bandpass PSD Projection (`project_wave_log_psd`):** `v4.0+` and `v5.x` folds apply least-squares linear detrending and zero-phase cosine-taper `[0.72, 3.10 Hz]` filtering prior to FFT projection onto 141 BPM bins (`40..180 BPM`, width `1 BPM`), removing low-frequency `1/f` drift.
3. **Continuous-Time Diagonal SSM (`ContinuousTimeDiagonalSSM`):** Discretizes diagonal state matrices via exact Zero-Order Hold (`exp(dt * A)`) using physical frame intervals `dt`, trained in $O(\log T)$ via parallel associative scan while supporting identical single-frame recurrent inference (`step()`).
4. **Anti-Leakage Mask (`cam_cond_mask`):** Zeros out biometric metadata (`[age, SBP, DBP, SpO2]`) before conditioning embeddings so HR estimates depend solely on optical cues (`[ITA, lux, fps, occlusion]`).
5. **Cross-Generation 30-Fold Ensemble (`OmniPhysNet.load_best_ensemble`):** Combines 5 folds each from `v3.1`, `v3.3`, `v4.0`, `v5.0`, `v5.1`, and `v5.2` using inverse aleatoric variance weighting and negative Shannon entropy certainty decoding.
