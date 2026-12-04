# OmniPhysNet v4.1: Multi-Domain Continuous-Time State-Space Estimation for Constraint-Resilient Facial Heart Rate Monitoring

**2027 IEEE Signal Processing Cup — Round 1 Technical Report**  
**Team:** FemtoSecSazz (`Team ID: 28898`)  
**Repository:** [https://github.com/usmedishetty/SPC-RRU](https://github.com/usmedishetty/SPC-RRU)

---

## Abstract

We present **FaceVitals (`OmniPhysNet v4.1`)**, a hybrid biophysical and neural framework for contactless Heart Rate (HR) extraction from standard RGB facial video under all seven deployment constraints of the 2027 IEEE Signal Processing Cup (**C1–C7**). The pipeline pairs a deterministic perceptual front-end—Kalman/Re-ID target tracking (`C3`), Lux-Conditioned Luminance Multi-Scale Retinex (`C1`), specular-filtered CIE $L^*a^*b^*$ Individual Typology Angle conditioning (`C2`), and surgical mask cheek gating (`C7`)—with a 15-fold cross-generation diversity ensemble (`v3.1 + v3.3 + v4.0`, `292,379` parameters per fold) scaled across **`1,280` verified real clinical and laboratory recordings**. Each fold couples a 7-zone Cross-Zone Vascular Attention encoder with per-zone orthogonal CHROM channels (preserving in-phase hospital arterial pulses without cross-zone median cancellation), an ITA-FiLM dilated causal TCN stem, a 2-layer Continuous-Time Zero-Order Hold (ZOH) diagonal State-Space Model (`C5`) via $O(\log L)$ Kogge–Stone scans, and a 141-bin ($1.0\text{ BPM}$ resolution) Spectral-Harmonic frequency network with octave-suppression regularization. Inside `v4.0` folds, `project_wave_log_psd` introduces linear detrending and differentiable zero-phase `[0.72, 3.10 Hz]` cardiac bandpass filtering (`temp = 2.0`), eliminating slow illumination/respiratory `1/f` leakage (`raw POS MAE: 19.75 -> 11.39 BPM`, `r: +0.466 -> +0.645` on unseen clinical data). Demographic attributes (`age, SBP, DBP, SpO2`) remain strictly zero-masked (`cam_cond_mask`). Evaluated via inverse aleatoric variance and negative Shannon-entropy fusion across untouched subject-disjoint test cohorts (`100.0%` coverage), `OmniPhysNet v4.1` achieves **`9.76 BPM`** Baseline, **`9.69 BPM`** Low Light (`C1`), **`9.07 BPM`** Ambient/Motion (`C3`, `r=0.503`), **`9.68 BPM`** `C5`, **`5.96 BPM`** Elderly `C6` (`r=0.804`), **`10.92 BPM`** Surgical Mask (`C7`), and **`0.02 BPM`** Fitzpatrick fairness gap on held-out Sri Ramachandra ward patients (`9.45 BPM` full `192`-video cohort), **`1.71 BPM` (`r=0.994`; `C7: 2.31 BPM, r=0.990`)** on unseen `UBFC-rPPG`, and **`5.96 BPM` (`C6 Elderly: 1.96 BPM, r=0.848`)** on unseen multi-domain `MCD-rPPG + rppg_biases`. End-to-end execution exports schema-validated MATLAB v7.3 `.mat` bundles at `14.13 ms` `p95` latency (**`3.81 BPM` MAE**, `100.0%` CRLB 95% coverage).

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

## 3. OmniPhysNet v4.1 Architecture & Clean-BP Spectral Path

`OmniPhysNet v4.1` fuses 15 cross-generation models ([`omniphys.py`](../src/models/omniphys.py), `292,379` parameters per fold) ingesting $X \in \mathbb{R}^{B \times 28 \times 300}$ and $c \in \mathbb{R}^{B \times 8}$:

1. **Anti-Leakage Camera Context Mask (`cam_cond_mask`):** Explicitly zeroes `[age, SBP, DBP, SpO2]` prior to conditioning so HR depends strictly on camera-observable inputs `[ITA, lux, fps, occlusion]`.
2. **In-Phase Cross-Zone Vascular + CHROM Encoder:** Computes de Haan CHROM projections dynamically per facial zone alongside `[R, G, B, POS]` ($5$ channels/zone) *without* subtracting cross-zone medians, preserving weak in-phase clinical pulsations while suppressing orthogonal specular motion.
3. **Clean-Bandpass PSD Projection (`v4.0`, `clean_spec_bp=True`):** Diagnostic ablation on `47` held-out Sri Ramachandra recordings revealed that un-detrended `project_wave_log_psd` suffered slow illumination/respiratory `1/f` bleed below `0.70 Hz` (`att_pos_spec MAE = 19.75`, `r = +0.466`). Applying closed-form least-squares linear detrending and a zero-phase differentiable cosine-taper bandpass (`0.72–3.10 Hz`, contrast `temp = 2.0`) raised raw POS signal correlation on unseen clinical patients from `+0.466` to `+0.645` (`MAE = 11.39` pre-network) and `1.84 BPM` (`r = 0.993`) on `UBFC8`.
4. **Dilated Causal TCN + Kogge–Stone ZOH SSM (`C5`) + Spectral-Harmonic Fusion:** Combined features traverse 4 causal depthwise TCN blocks ($d \in \{1, 2, 4, 8\}$) and a 2-layer `ContinuousTimeDiagonalSSM` via $O(\log L)$ associative scan ($8.6\times$ GPU step speedup). Rank-8 factorized attention yields BVP waveform $\hat{p}(t)$ ($8192$-pt FFT across 141 BPM bins) fused with `SpectralHarmonicHead` ($2f / 0.5f$ comb, `lambda_octave = 0.35`).
5. **Cross-Generation Inverse-Variance & Negative-Entropy Ensemble (`v4.1`):** `load_best_ensemble` + `predict_ensemble_batch` unify `v3.1` (`361`-rec base precision), `v3.3` (`980`-rec aging/extreme-HR weighted), and `v4.0` (`1,280`-rec Clean-BP PSD) using per-model inverse aleatoric variance $w_m = 1 / (\sigma_m^2 + 1)$ and Shannon certainty $1 - H(p)/\log(141)$, followed by CRLB routing and Viterbi clamping (`|dHR/dt| <= 8 BPM/s`). GPU inference throughput reaches **`5.17 ms` per 150-frame window** (~193 windows/s).

---

## 4. Multi-Domain Dataset Scaling (`361 -> 1,280` Train / `1,373` Total) & Benchmarks

We train strictly patient-disjoint 5-fold domain-stratified ensembles ([`train_clinical_omniphys.py`](../scripts/train_clinical_omniphys.py)) on NVIDIA RTX 4070 (`12 GB`) with isolated per-domain fold RNGs and zero train/test overlap across **`1,373` real recordings** (`1,280` training pool / `93` untouched held-out test):
- **Sri Ramachandra Hospital Clinical Dataset (`IEC/23/FEB/177/08`):** `192` clinical patient recordings (`145` train / `47` untouched held-out).
- **UBFC-rPPG (`IEEE TBME 2019`):** `42` subjects (`34` train / `8` held-out unseen; privacy-restricted subjects `21` and `27` strictly omitted).
- **AiPEX `rPPG Biases`:** `88` 15 fps clinical subjects from India and Sierra Leone (`71` train / `17` held-out).
- **MCD-rPPG Real Clinical Multi-Camera Cohort:** `1,051` real 2,400-frame hospital videos synced with wall-clock `meta/*.txt` and 100 Hz finger PPG (`111` `mcd_real` + `919` verified non-overlapping `mcd_real_extra` train videos, plus `21` untouched held-out test videos; `test_gids` overlap = `0`).

### Table 1: Official 15-Fold `OmniPhysNet v4.1` Benchmark (MAE BPM / Pearson $r$)

| Condition | Full Clin (`192` rec) | Held-Out Clin (`47` unseen) | Held-Out UBFC (`8` unseen) | Held-Out MCD+Bias (`38` unseen) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **`9.45`** / **`0.577`** | **`9.76`** / `0.408` | **`1.71`** / **`0.994`** | **`5.96`** / `0.582` |
| **C1: Low Light (`<= 50 lux`)** | `9.74` / `0.568` | **`9.69`** / **`0.381`** | **`1.81`** / **`0.993`** | **`5.99`** / `0.621` |
| **C2: Dark Skin (`ITA <= -35°`)** | `9.71` / `0.546` | **`9.78`** / **`0.388`** | `2.08` / `0.992` | **`5.83`** / `0.609` |
| **C3: Motion & Bystanders** | `9.77` / `0.565` | **`9.07`** / **`0.503`** | **`1.80`** / **`0.993`** | **`5.90`** / `0.593` |
| **C4: Low Resolution (`QVGA`)** | **`9.36`** / **`0.579`** | `10.21` / `0.334` | **`1.71`** / **`0.994`** | **`6.16`** / `0.604` |
| **C5: Low FPS (`10 fps` + GOP)** | **`9.55`** / **`0.584`** | **`9.68`** / **`0.409`** | **`1.75`** / **`0.994`** | **`5.71`** / `0.599` |
| **C6: Aging (`55–77` yrs)** | `7.53` / **`0.731`** (`n=27`) | **`5.96`** / `0.804` (`n=4`) | — | **`1.96`** / **`0.848`** (`n=17`) |
| **C7: Surgical Mask (`>= 40%`)** | **`9.77`** / **`0.535`** | **`10.92`** / **`0.276`** | **`2.31`** / **`0.990`** | **`5.67`** / **`0.618`** |

- **Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** **`0.26 BPM`** (Full Clinical `192` rec) | **`0.02 BPM`** (Held-Out Unseen Patients).
- **Held-Out Window Agreement (`bland_altman_verified.png`):** **`MAE = 10.29 BPM`**, **`r = 0.505`**, Bland–Altman Bias `+4.35 BPM` across 93 unseen validation recordings.
- **End-to-End Real-Video Bundle (`subject13`, `450` frames @ `29.8 fps`):** Verified MATLAB v7.3 `Round1_Baseline_None.mat` (**`MAE = 3.81 BPM`**, **`RMSE = 4.82 BPM`**, `CRLB 95% Coverage = 100.0%`, `p95` frame latency `14.13 ms`), BVP waveform correlation **`lag-r = 0.90`** (`GT=110.0 / Pred=107.0 BPM`, `Subj 37 low-HR GT=55.0 / Pred=56.0 BPM`).

### Table 2: Progression & Peer Comparison

| Team / Method | Unseen / Clinical Multi-Condition MAE | Static UBFC MAE | Masked-Face MAE | Coverage & Architecture Scope |
| :--- | :---: | :---: | :---: | :--- |
| **FemtoSecSazz (`OmniPhysNet v4.1`, 1,280-Vid 15-Fold)** | **`9.76`** Unseen (`C3: 9.07`, `C6: 5.96`), **`5.96`** MCD+Bias (`C6: 1.96`) | **`1.71`** (`r=0.994`) | **`2.31`** (`r=0.990`), **`5.67`** Multi | `100.0%` cov, `5.17 ms/win`, C1–C7 + `.mat` |
| **FemtoSecSazz (`OmniPhysNet v3.2`, 980-Vid 5-Fold)** | `9.99` Unseen (`C6: 6.30`), `6.57` MCD+Bias | `1.67` (`r=0.994`) | `2.28` (`r=0.990`) | `100.0%` cov, 5-fold baseline |
| **FemtoSecSazz (`OmniPhysNet v3.1`, 361-Vid 5-Fold)** | `8.42` Full / `10.21` Unseen (`5.21` MCD+Bias) | `1.98` (`r=0.992`) | `3.07` (`r=0.981`) | `100.0%` cov, 141-bin + CHROM |
| **FemtoSecSazz (`OmniPhysNet v2.1`, Prior)** | `7.82` Full / `12.11` Unseen (`r=0.168`) | `2.20` (`r=0.991`) | `3.07` | `100.0%` cov, 71-bin baseline |
| `Team-Kalman` (peer repo) | `11.64` (`MM-HE`; Dim `14.42`, Age 60+ `14.94`) | `7.34` (75 mixed) | Not isolated | Classical + neural Kalman |
| `ShaanNarendran` (peer repo) | Not reported | `0.848` | `8.562` | `37.08%` cov on mask, `0.025M` params |
| `Mukund1243` (peer repo) | Not reported | `0.549` (clean) | Not reported | Clean static Kalman baseline |

---

## 5. Verification, Ethics & References

1. **Automated Verification:** `14/14` `pytest` checks (`tests/`) pass (including `v4` Clean-BP round-trip & legacy default preservation); `scripts/run_syzygy_audit.py` passes `6/6` `.spec/` SDD & zero-hardcoding compliance checks.
2. **Ethics & Privacy:** Sri Ramachandra clinical data (`IEC/23/FEB/177/08`) follows organizer access rules; UBFC restricted subjects (`21`, `27`) are omitted everywhere.

### References
1. W. Wang, A. C. den Brinker, S. Stuijk, and G. de Haan, "Algorithmic Principles of Remote PPG," *IEEE Trans. Biomed. Eng.*, vol. 64, no. 7, pp. 1479–1491, 2017.
2. G. de Haan and V. Jeanne, "Robust Pulse Rate From Chrominance-Based rPPG," *IEEE Trans. Biomed. Eng.*, vol. 60, no. 10, pp. 2878–2886, 2013 (CHROM).
3. S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, and J. Dubois, "Unsupervised skin tissue segmentation for remote photoplethysmography," *Pattern Recognit. Lett.*, vol. 124, pp. 82–90, 2019 (UBFC-rPPG).
4. A. Gu and T. Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces," *arXiv:2312.00752*, 2023.
5. Sri Ramachandra Institute of Higher Education and Research, Clinical Multimodal rPPG Benchmark (`IEC/23/FEB/177/08`), IEEE Signal Processing Cup 2027.
