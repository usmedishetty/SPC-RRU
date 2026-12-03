# OmniPhysNet v3.1: High-Resolution Continuous-Time State-Space Estimation for Constraint-Resilient Facial Heart Rate Monitoring

**2027 IEEE Signal Processing Cup — Round 1 Technical Report**  
**Team:** FemtoSecSazz (`Team ID: 28898`)  
**Repository:** [https://github.com/usmedishetty/SPC-RRU](https://github.com/usmedishetty/SPC-RRU)

---

## Abstract

We present **FaceVitals (`OmniPhysNet v3.1`)**, a hybrid biophysical and neural architecture for contactless Heart Rate (HR) extraction from standard RGB facial video under all seven deployment constraints of the 2027 IEEE Signal Processing Cup (**C1–C7**). The system combines a deterministic perceptual front-end—Kalman/Re-ID target tracking (`C3`), Lux-Conditioned Luminance Multi-Scale Retinex (`C1`), specular-filtered CIE $L^*a^*b^*$ Individual Typology Angle conditioning (`C2`), and lower-face surgical mask gating (`C7`)—with a 5-fold `OmniPhysNet v3.1` sequence ensemble (`292,379` parameters per fold). Each fold pairs a 7-zone Cross-Zone Vascular Attention encoder augmented with per-zone orthogonal CHROM channels (preserving in-phase hospital arterial pulses without cross-zone median cancellation), an ITA-FiLM dilated causal TCN stem, a 2-layer Continuous-Time Zero-Order Hold (ZOH) diagonal State-Space Model (`C5`) via $O(\log L)$ Kogge–Stone scans, and a 141-bin ($1.0\text{ BPM}$ resolution) Spectral-Harmonic frequency network with $8192$-point zero-padded waveform FFT projection, $2f/0.5f$ harmonic lookup, and octave-suppression regularization. Demographic attributes (`age, SBP, DBP, SpO2`) are strictly masked (`cam_cond_mask`). Using inverse aleatoric variance weighting and negative Shannon-entropy spectral certainty fusion across 5 folds, subject-disjoint unseen evaluations achieve **`1.98 BPM` Subject MAE (`r = 0.992`)** on unseen `UBFC-rPPG`, **`3.07 BPM` (`r = 0.981`)** under surgical masks (`C7`), **`5.21 BPM` (`r = 0.646`, `1.11 BPM` elderly `r = 0.950`)** on unseen multi-domain `MCD-rPPG` + `rppg_biases` recordings, and **`10.21 BPM` (`r = 0.415`, fairness gap `0.07 BPM`)** on held-out unseen Sri Ramachandra Hospital ward patients (`8.42 BPM`, `r = 0.729` across all 192 clinical recordings). End-to-end execution runs within `13.85 ms` `p95` multi-fold latency (`7.25 BPM` MAE, `100.0%` CRLB 95% coverage) and produces schema-validated MATLAB v7.3 `.mat` bundles.

---

## 1. Introduction & Deployment Constraints (C1–C7)

Remote photoplethysmography (rPPG) estimates cardiac periodicity from subtle superficial skin reflectance modulations (~$10^{-3}$ relative amplitude). Clinical wards and ambulatory telehealth degrade single-hypothesis projection methods such as POS and CHROM across seven simultaneous operating constraints:

1. **C1 (Low Light, $\le 50\text{ lux}$):** Reduced photon flux lowers camera SNR and increases sensor quantization noise.
2. **C2 (Skin Tone & Dermatological Diversity):** High epidermal melanin attenuates green-band pulse amplitude across Fitzpatrick V–VI, while vitiligo creates spatially heterogeneous pigmentation.
3. **C3 (Multi-Person Scenes & Motion):** Background bystanders cause ROI identity switches (`IDSW`), and head translations inject motion harmonics into RGB traces.
4. **C4 (Low Spatial Resolution):** VGA (`640x480`) and QVGA (`320x240`) video reduces pixel support per vascular ROI.
5. **C5 (Low Bitrate & Frame Rate, $\le 500\text{ kbps}$, $\le 10\text{ fps}$):** Variable inter-frame intervals break fixed-step convolutions, while GOP compression ripple (`~2.5 Hz`) mimics tachycardia.
6. **C6 (Aging Skin, `55–77` Years):** Deeper facial wrinkles and altered vascular compliance modulate pulse waveform shape.
7. **C7 (Masked Faces, $\ge 40\%$ Lower-Face Occlusion):** Surgical masks obscure cheeks and inject fabric-motion artifacts.

---

## 2. Perceptual Front-End & Classical Signal Conditioning

Every input frame $I_t \in \mathbb{N}^{H \times W \times 3}$ traverses a causal preprocessing pipeline ([`process_round1.py`](../src/submission/process_round1.py)):

1. **LC-MSR Illumination Normalization (C1):** [`retinex.py`](../src/preprocessing/retinex.py) computes linearized sRGB illuminance $E$ and applies $\beta = \sigma(\kappa (50 - E))$. Above $\sim 136\text{ lux}$ ($\beta < 10^{-3}$), bright frames bypass Retinex bit-exactly; in dark scenes, Multi-Scale Retinex ($\sigma \in \{15, 80, 250\}$) acts strictly on $Y_{\text{lin}}$ with shared RGB scaling to preserve hemoglobin absorption ratios.
2. **Target-Locked 7-Zone Tracker & Mask Gate (C3, C7):** [`face_tracker.py`](../src/preprocessing/face_tracker.py) stabilizes one primary subject via Kalman tracking and upper-face Re-ID across 7 vascular regions (center/left/right forehead, glabella, left/right periocular, left/right cheeks). Under surgical masks, [`occlusion.py`](../src/preprocessing/occlusion.py) zeroes cheek attention weights (`0.00`) and shifts weight to forehead (`~0.40`) and periocular zones (`~0.60`).
3. **Specular-Filtered CIE $L^*a^*b^*$ ITA Conditioning (C2):** [`ita.py`](../src/preprocessing/ita.py) filters glare ($L^* > 95$) and shadows ($L^* < 12$), guards against negative-$b^*$ cool-illuminant poles when $L^* > 50$, and tracks spatial dispersion $\sigma_{\text{ITA}}$ for vitiligo without static YCrCb boxes.
4. **Canonical 28-Channel Tensor Construction:** Each zone yields `[R, G, B, POS]` (Wang *et al.*, *IEEE TBME 2017*), resampled to $30\text{ Hz}$ ($T = 300$), zero-phase bandpassed over $[0.65, 3.2\text{ Hz}]$, normalized by joint RGB ROI RMS, and smooth-bounded via $4 \tanh(\cdot / 4)$.

---

## 3. OmniPhysNet v3.1 Architecture

`OmniPhysNet v3.1` ([`omniphys.py`](../src/models/omniphys.py), `292,379` parameters per fold) ingests $X \in \mathbb{R}^{B \times 28 \times 300}$ and $c \in \mathbb{R}^{B \times 8}$:

1. **Anti-Leakage Camera Context Mask (`cam_cond_mask`):** Explicitly zeroes `[age, SBP, DBP, SpO2]` prior to conditioning so HR depends strictly on camera-observable inputs `[ITA, lux, fps, occlusion]`.
2. **In-Phase Cross-Zone Vascular + CHROM Encoder:** Computes de Haan CHROM projections dynamically per facial zone alongside `[R, G, B, POS]` ($5$ channels/zone) *without* subtracting cross-zone medians, preserving weak in-phase arterial pulsation across low-SNR clinical ward recordings while supplying orthogonal specular-motion suppression. A 2-layer Transformer outputs soft quality weights and `zone_spectra` on 141 BPM bins (`[40..180, width=1]`).
3. **Dilated Causal TCN + Kogge–Stone ZOH SSM (`C5`):** Combined stem and cross-zone features pass through 4 causal depthwise residual TCN blocks ($d \in \{1, 2, 4, 8\}$) with ITA-FiLM modulation and a 2-layer `ContinuousTimeDiagonalSSM` ($\bar{A}_t = \exp(A \Delta t)$, $\bar{B}_t = A^{-1}(\bar{A}_t - I)B$) evaluated via $O(\log L)$ associative scan ($8.6\times$ GPU step speedup).
4. **141-Bin Spectral-Harmonic Head & Octave Regularization:** Rank-8 `FactorizedPhysAttention` separates pulsatile hemodynamics from slow motion texture. Reconstructed BVP waveforms $\hat{p}(t)$ are zero-padded to $8192$ FFT points for sub-BPM (`0.22 BPM`) spectral projection into 141 BPM bins, paired with $2f / 0.5f$ harmonic comb lookup and an explicit octave-suppression penalty (`lambda_octave = 0.35`).
5. **Inverse-Variance & Negative-Entropy Ensemble Decoding (`predict_ensemble_batch`):** Models across all 5 folds are weighted per window by inverse aleatoric variance $w_m = 1 / (\sigma_m^2 + 1)$, and `[spec, bin, wave]` heads are weighted dynamically by normalized Shannon certainty $1 - H(p)/\log(141)$, feeding CRLB routing and Viterbi trajectory clamping (`|dHR/dt| <= 8 BPM/s`).

---

## 4. Training Cohort & Official Multi-Domain Benchmarks

We train a **5-fold domain-stratified, patient-disjoint ensemble** ([`train_clinical_omniphys.py`](../scripts/train_clinical_omniphys.py)) on NVIDIA RTX 4070 (`12 GB`) with inverse-frequency domain sampling (`25%` per domain batch):
- **Sri Ramachandra Hospital Clinical Dataset (`IEC/23/FEB/177/08`):** `192` quality recordings (`145` train pool / `47` untouched patient-disjoint held-out test).
- **UBFC-rPPG (`IEEE TBME 2019`):** `42` subjects (`34` train pool / `8` held-out unseen subjects, excluding restricted subjects `21` and `27`).
- **AiPEX `rPPG Biases`:** `88` 15 fps real recordings from Indian and Sierra Leone cohorts (`71` train / `17` held-out).
- **MCD-rPPG Real Clinical Multi-Camera Cohort:** `132` 2,400-frame real hospital videos synced with wall-clock `meta/*.txt` timestamps and 100 Hz finger PPG (`111` train / `21` held-out); expanded cleanly into `mcd_real_extra/` (`621` additional real videos) for subsequent Phase C scaling while keeping the 4-cohort benchmark splits invariant.
- Fold validation composite MAEs across folds 0–4 reached `[9.21, 14.61, 11.93, 10.84, 12.27] BPM`.

### Table 1: Official 5-Fold `OmniPhysNet v3.1` Benchmark (MAE BPM / Pearson $r$)

| Condition | Full Clin (`192` rec) | Held-Out Clin (`47` unseen) | Held-Out UBFC (`8` unseen) | Held-Out MCD+Bias (`38` unseen) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | `8.42` / `0.729` | `10.21` / **`0.415`** | **`1.98`** / **`0.992`** | `5.21` / `0.646` |
| **C1: Low Light (`<= 50 lux`)** | `9.54` / `0.640` | `10.07` / `0.351` | **`2.14`** / **`0.990`** | `4.95` / `0.650` |
| **C2: Dark Skin (`ITA <= -35°`)** | `9.07` / `0.680` | `10.14` / `0.426` | **`2.10`** / **`0.991`** | `5.35` / `0.621` |
| **C3: Motion & Bystanders** | `9.06` / `0.669` | `10.28` / `0.394` | **`2.07`** / **`0.991`** | `5.39` / `0.637` |
| **C4: Low Resolution (`QVGA`)** | `8.22` / `0.722` | `10.60` / `0.329` | **`1.98`** / **`0.992`** | `5.03` / `0.683` |
| **C5: Low FPS (`10 fps` + GOP)** | `8.86` / `0.702` | `10.06` / **`0.452`** | **`2.13`** / **`0.990`** | `5.11` / `0.635` |
| **C6: Aging (`55–77` yrs)** | **`7.62`** / `0.661` (`n=27`) | **`7.17`** / `0.524` (`n=4`) | — | **`1.11`** / **`0.950`** (`n=17`) |
| **C7: Surgical Mask (`>= 40%`)** | `9.01` / `0.674` | `11.57` / `0.268` | **`3.07`** / **`0.981`** | `5.65` / `0.558` |

- **Fitzpatrick Fairness Gap (`|C2 - Baseline|`):** `0.65 BPM` (Full Clinical `192` rec) | **`0.07 BPM`** (Held-Out Unseen Patients).
- **Held-Out Window Agreement (`bland_altman_verified.png`):** `MAE = 9.07 BPM`, `r = 0.578`, Bland–Altman Bias `+2.23 BPM` across 93 unseen validation recordings.
- **End-to-End Real-Video Bundle (`subject13`, `450` frames @ `29.8 fps`):** Verified MATLAB v7.3 `Round1_Baseline_None.mat` (`MAE = 7.25 BPM`, `RMSE = 7.73 BPM`, `CRLB 95% Coverage = 100.0%`, `p95` latency `13.85 ms`), BVP waveform correlation `lag-r = 0.90`.

### Table 2: Peer Repository Comparison

| Team / Method | Unseen / Clinical Multi-Condition MAE | Static UBFC MAE | Masked-Face MAE | Coverage & Architecture Scope |
| :--- | :---: | :---: | :---: | :--- |
| **FemtoSecSazz (`OmniPhysNet v3.1`, 5-Fold)** | `8.42` Full / **`10.21`** Unseen Clin (`5.21` MCD+Bias, **`1.11`** Aged MCD) | **`1.98`** (`r=0.992`) | **`3.07`** | `100.0%` cov, `0.292M`/fold, C1–C7 + MATLAB `.mat` |
| **FemtoSecSazz (`OmniPhysNet v2.1`, Prior)** | `7.82` Full / `12.11` Unseen (`r=0.168`) | `2.20` (`r=0.991`) | `3.07` | `100.0%` cov, `0.275M`/fold, 71-bin baseline |
| `Team-Kalman` (peer repo) | `11.64` (`MM-HE`; Dim `14.42`, Age 60+ `14.94`) | `7.34` (75 mixed) | Not isolated | Classical + neural Kalman |
| `ShaanNarendran` (peer repo) | Not reported | `0.848` | `8.562` | `37.08%` cov on mask, `0.025M` params |
| `Mukund1243` (peer repo) | Not reported | `0.549` (clean) | Not reported | Clean static Kalman baseline |

---

## 5. Verification, Ethics & References

1. **Automated Verification:** `13/13` `pytest` checks (`tests/`) pass; `scripts/run_syzygy_audit.py` passes `6/6` `.spec/` SDD & zero-hardcoding compliance checks.
2. **Ethics & Privacy:** Sri Ramachandra clinical data (`IEC/23/FEB/177/08`) follows organizer access rules; UBFC restricted subjects (`21`, `27`) are omitted everywhere.

### References
1. W. Wang, A. C. den Brinker, S. Stuijk, and G. de Haan, "Algorithmic Principles of Remote PPG," *IEEE Trans. Biomed. Eng.*, vol. 64, no. 7, pp. 1479–1491, 2017.
2. G. de Haan and V. Jeanne, "Robust Pulse Rate From Chrominance-Based rPPG," *IEEE Trans. Biomed. Eng.*, vol. 60, no. 10, pp. 2878–2886, 2013 (CHROM).
3. S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, and J. Dubois, "Unsupervised skin tissue segmentation for remote photoplethysmography," *Pattern Recognit. Lett.*, vol. 124, pp. 82–90, 2019 (UBFC-rPPG).
4. A. Gu and T. Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces," *arXiv:2312.00752*, 2023.
5. Sri Ramachandra Institute of Higher Education and Research, Clinical Multimodal rPPG Benchmark (`IEC/23/FEB/177/08`), IEEE Signal Processing Cup 2027.
