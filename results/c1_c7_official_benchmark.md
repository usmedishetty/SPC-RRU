# Official IEEE SP Cup 2027 Phase 1 Benchmark Results
**Model Evaluated:** OmniPhysNet (Triple-Head Continuous-Time State-Space ODE)
**Checkpoint:** `omniphys_continuous_best.pt`
**Evaluation Cohort:** Sri Ramachandra Hospital Clinical Patient Dataset (192 recordings; 47 unseen patient-disjoint validation recordings)
**Timestamp:** 2026-12-03 18:19:55

## C1 - C7 Constraint Performance Matrix (Full Clinical Cohort)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **16.15** | 16.48 | 19.06 | 0.390 | 100.0% | 0.33 |
| **C1: Low Light (<=50 lux)** | **30.42** | 30.28 | 33.44 | 0.191 | 100.0% | 0.39 |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **16.32** | 16.68 | 19.28 | 0.366 | 100.0% | 0.32 |
| **C3: Motion & Bystanders** | **16.15** | 16.08 | 18.97 | 0.373 | 100.0% | 0.32 |
| **C4: Low Resolution (QVGA)** | **16.14** | 16.47 | 19.06 | 0.390 | 100.0% | 0.33 |
| **C5: Low FPS & Low Bitrate** | **18.47** | 18.88 | 21.80 | 0.350 | 100.0% | 0.34 |
| **C6: Aging Skin (55-77 yrs)** | **15.26** | 16.43 | 18.32 | 0.325 | 100.0% | 0.28 |
| **C7: Surgical Mask (>=40%)** | **15.89** | 16.24 | 18.81 | 0.392 | 100.0% | 0.32 |

## Held-Out Unseen Patient Validation Matrix (20% Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **15.61** | 15.32 | 18.24 | 0.383 | 100.0% |
| **C1: Low Light (<=50 lux)** | **31.49** | 31.85 | 34.34 | 0.095 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **15.92** | 15.74 | 18.75 | 0.342 | 100.0% |
| **C3: Motion & Bystanders** | **15.94** | 15.22 | 18.37 | 0.315 | 100.0% |
| **C4: Low Resolution (QVGA)** | **15.61** | 15.32 | 18.24 | 0.383 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **19.06** | 19.20 | 22.45 | 0.055 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **12.62** | 12.78 | 14.70 | 0.764 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **15.62** | 15.40 | 18.23 | 0.365 | 100.0% |

**Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** `0.17 BPM` (Full) | `0.31 BPM` (Held-Out Unseen Patients)

## Architecture Highlights
1. **Triple-Head HR Fusion:** Combines scalar HR regression, 71-bin Gaussian-smoothed distribution soft-argmax, and differentiable FFT waveform logits (`A_bins`).
2. **Canonical 30 Hz Resampling + True C5 Decimation:** Handles 15–60 fps clinical capture variation cleanly and evaluates C5 via true `stride=3` decimation + `2.5 Hz` GOP notch filtering.
3. **Patient-Disjoint Training & Physics Stress Augmentation:** Disjoint train/validation split across 103 unique patients with `SPEED_AUG` (`0.85–1.20x`) and C1/C3/C5/C7 stress simulation.