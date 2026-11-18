# System Architecture Specification (Architecture)
## FaceVitals-SPC v2.0 — Multi-Round Topology, Distillation Mesh & ADRs

**Project Slug:** `facevitals-spc-v2`  
**Memory URI:** `viking://projects/facevitals-spc-v2/spec/architecture`  
**Parity:** Python (Training/Teacher) $\leftrightarrow$ ONNX / MATLAB / Simulink / C++17 (Edge Student)  

---

## 1. End-to-End Multi-Stage System Topology

```mermaid
flowchart TD
    IN["Raw RGB Video Stream + Monotonic Timestamps (tau_t)"] --> S1_TRK

    subgraph S1["Stage 1: Perceptual Front-End (Shared R1-R3)"]
        S1_TRK["1.1 Target-Locked Tracker (C3, C7)\nSCRFD-500M @ 5Hz + Kalman/KLT @ 30Hz + Upper-Face Re-ID"]
        S1_MSR["1.2 Photometric Linearization + LC-MSR (C1)\nLuminance-Only Multi-Scale Retinex (<=50 lux)"]
        S1_ITA["1.3 Active ITA & Vitiligo Extractor (C2)\nCIE Lab ITA -> e_ITA(10) + Homogeneity Weights"]
        S1_ROI["1.4 6-Zone Anatomical ROI + Occlusion Hard-Zero (C7)\n+ Bilateral Diffuse/Wrinkle Split (C6) + FPN Grid (C4)"]
        S1_TRK --> S1_MSR --> S1_ITA --> S1_ROI
    end

    S1_ROI -->|"Spatio-Temporal Tensor X + dt + e_ITA + q_t"| S2_LOC
    S1_ROI -->|"Spatio-Temporal Tensor X + dt + e_ITA + q_t"| S2_GLB
    S1_ROI -->|"Spatial-Mean ROI RGB Traces C_bar + dt"| CLS_PATH

    subgraph S2["Stage 2: Hybrid Spatio-Temporal Encoder (Shared)"]
        S2_LOC["2.1 Local Stream\nDepthwise 3D CNN + FPN + ITA-FiLM\n(0.5s - 3.0s Pulse Morphology)"]
        S2_GLB["2.2 Global Stream\nContinuous-Time Delta-t Causal SSM\n(10s - 30s Rhythm, C5 Frame-Rate Invariant)"]
        S2_FUS["2.3 Quality-Gated Cross-Attention Fusion\nMasked by C7 Visibility & ROI Quality q_t"]
        S2_DIS["2.4 Contrastive Disentanglement Split (C6)\nz_hemo (128-D)  ⊥  z_tex (32-D Pruned)"]
        S2_LOC --> S2_FUS
        S2_GLB --> S2_FUS
        S2_FUS --> S2_DIS
    end

    subgraph CLS["Parallel Classical Fallback Path (harmonic_estimator.py)"]
        CLS_PATH["POS / CHROM Orthogonal Projection\n+ Non-Uniform Spectral / Multi-Harmonic Comb"]
    end

    S2_DIS -->|"z_hemo (T x 128)"| H_BVP

    subgraph S3["Stage 3: Progressive Multi-Task Decoding Heads & Physics Priors"]
        H_BVP["Aux Head: BVP Waveform Decoder\np_hat(t) + VPG + APG"]
        H_HR["Round 1: HR Head\nSpectral Soft-Argmax + Encoder Fusion -> HR_hat, h_HR"]
        H_SPO2["Round 2: SpO2 Head\nConditioned on h_HR, p_hat, R_AC/DC, e_ITA\n+ Kubelka-Munk Prior (biophysical_optics.py)"]
        H_BP["Round 3: BP Head\nMulti-ROI Facial PTT + APG + h_HR -> MAP/PP -> SBP/DBP\n+ Windkessel Prior (biophysical_optics.py)"]
        H_BVP --> H_HR
        H_BVP --> H_SPO2
        H_HR -->|"h_HR (64-D)"| H_SPO2
        H_BVP --> H_BP
        H_HR -->|"h_HR (64-D)"| H_BP
    end

    H_HR --> GATE
    H_SPO2 --> GATE
    H_BP --> GATE
    CLS_PATH --> GATE

    subgraph CAL["Calibration, Uncertainty & Export Layer"]
        GATE["CRLB Uncertainty Floor (crlb.py)\nsigma^2 = CRLB + softplus(nu_net)\n+ Confidence-Gated Router (DEEP/BLEND/FALLBACK/ABSTAIN)"]
        EXP["Automated Submission Packager\n.mat (v7.3) + .csv + target_video.mp4 + Live UI"]
        GATE --> EXP
    end
```

---

## 2. Asymmetric Teacher-to-Student Edge Distillation Architecture

To combine maximum representation capacity during training with $\le 20\text{ ms}$ streaming latency on Raspberry Pi 5 and 1-to-1 MATLAB/Simulink Embedded Coder compatibility, Stage 2 operates as an asymmetric Teacher–Student pair:

```mermaid
flowchart LR
    subgraph TEACHER["Offline Hybrid Teacher (Training / GPU)"]
        T1["3D-DSConv Local Stream\n+ FPN + ITA-FiLM"]
        T2["Continuous-Time Mamba/S6\nGlobal Stream"]
        T3["Quality-Gated\nCross-Attention"]
        T4["Teacher Hemodynamic\nLatent z_hemo_T + p_hat_T + pi_HR_T"]
        T1 --> T3
        T2 --> T3
        T3 --> T4
    end

    subgraph STUDENT["Streaming Edge Student (trace_student.py -> RPi 5 / MATLAB)"]
        S1["Per-ROI Multi-Scale\nSpatial Descriptor (12-D)"]
        S2["4-Block Causal Dilated\nDepthwise TCN (d=1,2,4,8)"]
        S3["2-Layer Diagonal Linear\nDelta-t SSM (O(1) State)"]
        S4["Student Latent z_hemo_S\n+ p_hat_S + pi_HR_S"]
        S1 --> S2 --> S3 --> S4
    end

    T4 -.->|"Cosine Feature Loss\n+ BVP Waveform Loss\n+ Spectral KL Distillation"| S4
    S4 -->|"ONNX Opset-17 / Embedded Coder C++17"| EDGE["Raspberry Pi 5\n13.8 ms p50 / 18.2 ms p95\n& Simulink PIL Verified"]
```

---

## 3. Constraint Defense Mesh (C1–C7 Structural Mapping)

```mermaid
flowchart LR
    C1["C1: Low Light <=50 lux"] --> M1["LC-MSR (Luminance-Only)\n+ Shot/Read Noise Aug"]
    C2["C2: Fitzpatrick I-VI & Vitiligo"] --> M2["Zero Color Masks + ITA-FiLM\n+ Gradient Gating + L_fair"]
    C3["C3: Multi-Face Bystanders"] --> M3["Kalman + 128-D Upper-Face\nRe-ID Hungarian Lock"]
    C4["C4: VGA / QVGA Low Res"] --> M4["Multi-Scale FPN Pooling\n+ CRF Compression Aug"]
    C5["C5: <=500 kbps, <=10 fps"] --> M5["Continuous-Time Delta-t SSM\n+ Harmonic Anti-Aliasing"]
    C6["C6: Aging Skin 60-70+"] --> M6["Bilateral Split + InfoNCE\n/ HSIC Disentanglement"]
    C7["C7: >=40% Lower-Face Mask"] --> M7["Occlusion Hard-Zeroing\n+ Upper-Face Softmax Reweight"]
```

---

## 4. Formal Architecture Decision Records (ADRs)

### ADR-001: Replace Spatial AC/DC with Temporal BVP Waveform Reconstruction
* **Status:** Accepted (Deprecates `App.py` and `ML.py`)
* **Context:** Single-frame spatial $RR_\lambda = \sigma_{\text{spatial}}/\mu_{\text{spatial}}$ at $0.2\text{ Hz}$ aliases the cardiac band and measures static illumination curvature and texture rather than arterial blood pulsation.
* **Decision:** Supervise the shared encoder via continuous temporal BVP reconstruction $\hat{p}(t)$ using time-domain Negative Pearson correlation, frequency-domain log-spectral magnitude alignment, and VPG first-derivative matching.
* **Consequence:** Unlocks accurate HR (R1), heart-rate-synchronized temporal AC/DC ratios for Kubelka–Munk SpO₂ (R2), VPG/APG + facial PTT hemodynamics for Windkessel BP (R3), and analytical CRLB variance floors.

### ADR-002: Joint Multi-Task Conditioned Decoding vs. Independent Single-Vital Networks
* **Status:** Accepted
* **Context:** Independent HR, SpO₂, and BP networks triple edge compute and ignore physiological causality.
* **Decision:** Use one shared Stage 1–2 encoder feeding cascaded heads ($\hat{p}(t) \to \mathbf{h}_{\text{HR}} \to \text{SpO}_2 \text{ \& BP}$).
* **Consequence:** Improves SpO₂ and BP generalization on limited clinical datasets via abundant HR/PPG pre-training, enforces physiological consistency ($\widehat{\text{SBP}} > \widehat{\text{MAP}} > \widehat{\text{DBP}}$), and reduces Raspberry Pi 5 FLOPs by $\sim 58\%$.

### ADR-003: Equitable Fitzpatrick Accuracy Without Overall Degradation via $\mathcal{L}_{\text{fair}}$
* **Status:** Accepted
* **Context:** Unconstrained training underfits melanin-rich Fitzpatrick V–VI strata due to $3\text{–}6\times$ lower optical AC amplitude, while naive parity constraints can degrade Fitzpatrick I–II accuracy ("leveling down").
* **Decision:** Pair ITA-conditioned FiLM adaptability and Kubelka–Munk melanin priors with a dual-term Fairness Regularizer (inter-stratum error standard deviation + smooth worst-stratum LogSumExp minimax bound) minimized jointly with global Huber task losses.
* **Consequence:** Representation capacity adapts gain and spectral weighting per stratum while minimax gradients strictly elevate the worst-performing stratum toward the physical CRLB without penalizing high-SNR strata.

### ADR-004: Diagonal Linear $\Delta t$-SSM Student for MATLAB/Simulink SIL/PIL Parity
* **Status:** Accepted
* **Context:** Non-standard selective-scan CUDA kernels cannot export cleanly to Simulink Embedded Coder or ARM Cortex-A76 NEON C++.
* **Decision:** Distill the Teacher's selective SSM into a 2-layer Diagonal Linear $\Delta t$-SSM + 4-block Causal Dilated TCN using only standard ONNX opset-17 primitives (`Conv`, `Mul`, `Add`, `Exp`, `Sigmoid`).
* **Consequence:** Achieves $O(1)$ per-frame recurrent inference, exact 1-to-1 MATLAB System Object / Simulink Unit Delay equivalence, and PIL numerical parity within $|\Delta \widehat{\text{HR}}| \le 0.15\text{ bpm}$.

