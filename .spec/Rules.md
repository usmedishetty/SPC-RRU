# Engineering Rules, ASD-STE100 Anti-Slop & Agent Directives (Rules)
## FaceVitals-SPC v2.0 — Mandatory Governance Standard

**Project Slug:** `facevitals-spc-v2`  
**Memory URI:** `viking://projects/facevitals-spc-v2/spec/rules`  
**Enforcement Level:** Hard CI/CD & Review Gate  

---

## 1. Zero-Hardcoding Contract

Every module in `usmedishetty/SPC-RRU` and FaceVitals-SPC v2.0 must obey five absolute prohibitions:

1. **No Static Skin-Color Thresholds:** Hardcoded RGB, HSV, or YCrCb pixel filters (such as legacy `App.py` `Cr in [133, 180]`) are banned. Skin segmentation must use geometric facial landmarks, semantic parsing, and continuous ITA-conditioned weights.
2. **No Uncalibrated Magic Thresholds:** Router thresholds ($\tau_{\text{high}}, \tau_{\text{low}}$), Re-ID cosine gates ($\tau_{\text{id}}$), and occlusion cutoffs ($\tau_{\text{vis}}$) must originate from validation-fold ROC/risk-coverage calibration stored in a versioned, checksummed manifest—never arbitrary literals inside inference logic.
3. **No Fabricated or Clamped Clinical Defaults:** When face tracking fails, lighting drops below signal recovery, or occlusion hides all upper-face ROIs, the system must transition to `ABSTAIN` and emit `NaN` plus an explicit fault code. Returning synthetic "healthy" values (e.g., `72 bpm`, `98%`, `120/80 mmHg`) is a critical defect.
4. **No Absolute Machine-Specific Paths:** Hardcoded local filesystem paths (such as `/Users/arulselvir/...`) are prohibited. All file paths must resolve from CLI arguments, environment variables, or schema-validated YAML/JSON configs.
5. **No Mock Data in Pipelines or Reports:** Every reported MAE, RMSE, Pearson $r$, latency value, and ablation table must come from reproducible execution over real or explicitly documented physics-simulated datasets.

---

## 2. Scientific & Signal-Processing Integrity Rules

1. **Strict Causal Streaming:** No temporal layer, filter, detrender, or normalizer in the inference path may read future frames ($t' > t$). Zero-phase `filtfilt` is permitted *only* for offline ground-truth reference alignment, never inside the live streaming estimator.
2. **Photometric Linearity & Chromaticity Preservation:** All optical processing (LC-MSR, ITA, Kubelka–Munk AC/DC extraction) must operate on gamma-linearized RGB values ($I_{\text{lin}}$). Unsharp masking or independent per-channel histogram equalization is forbidden prior to physiological extraction.
3. **Participant-Disjoint Validation:** Train, validation, and test splits must strictly partition by `subject_id` (`GroupShuffleSplit` / `GroupKFold`). Video-level splitting that leaks the same subject across folds is banned.
4. **Train–Inference Parity:** Stage 1 preprocessing (tracker, LC-MSR, ITA, 6-zone ROI crops, normalization) must execute through a single shared implementation used identically during training, offline validation, and edge streaming.
5. **CRLB Physical Honesty:** Predictive variance $\hat{\sigma}^2$ must always be lower-bounded by the instantaneous Cramér–Rao Lower Bound (`crlb.py`).

---

## 3. MATLAB / Simulink & Edge Deployment Parity Rules

1. **Standard Operator Subset Only:** The Edge Student (`trace_student.py`) must use exclusively ONNX opset-17 standard operators (`Conv`, `Mul`, `Add`, `Exp`, `Sigmoid`, `Relu`, `MatMul`) compatible with MATLAB Deep Learning Toolbox and Simulink Embedded Coder C++17 generation.
2. **Four-Stage MathWorks Verification Gate:** No model enters Round 3 live hardware deployment without passing all four stages sequentially:
   - Stage A: Offline Algorithm Validation (Python + MATLAB parity)
   - Stage B: Streaming Simulation (stateful ring buffers + $O(1)$ SSM step)
   - Stage C: SIL / PIL Verification ($|\Delta \widehat{\text{HR}}| \le 0.15\text{ bpm}$, $|\Delta \widehat{\text{SpO}}_2| \le 0.05\%$)
   - Stage D: Standalone Raspberry Pi 5 Profiling ($\text{p95 latency} \le 20.0\text{ ms}$, $\text{RAM} \le 250\text{ MB}$)

---

## 4. ASD-STE100 Technical Writing & Anti-Slop Directives

All specifications, competition reports, slide decks, and docstrings must adhere to **ASD-STE100 Simplified Technical English**:

1. **Active Voice & Imperative Clarity:** Write direct, verifiable engineering statements ("The router switches to the classical estimator when SQI falls below $\tau_{\text{low}}$") rather than passive or vague prose.
2. **Banned AI-Slop Vocabulary:** Eliminate empty superlatives and marketing filler (*"revolutionary"*, *"game-changing"*, *"seamlessly leverages"*, *"cutting-edge paradigm"*, *"unlock unprecedented"*). Every technical claim must pair with a mathematical equation, tensor dimension, or empirical metric.
3. **One Concept per Sentence:** Keep procedural steps concise ($\le 25$ words per instruction) and define every symbol on first use.
4. **Automated Validation Gate:** Run `STE100Validator` on all `.spec/` documents and report sections before final submission freeze.

---

## 5. Ethics, Privacy & Competition Compliance Rules

1. **IRB & Consent Documentation:** Any team-recorded human videos require active Institutional Review Board (IRB) approval and signed participant informed consent submitted in Round 1.
2. **Organizer Dataset Attestation:** Access to the Sri Ramachandra Hospital dataset requires signed copyright/legal agreement and self-attestation prior to model training.
3. **On-Device Privacy:** Edge streaming mode processes facial video strictly in volatile RAM; raw video frames are written to disk *only* when explicit competition-artifact recording is toggled on by the operator.
4. **Communication Rule:** All competition correspondence with the IEEE SPC 2027 organizing committee must copy `sp-competitions@listserv.ieee.org`.
