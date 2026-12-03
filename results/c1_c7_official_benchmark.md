# Official IEEE SP Cup 2027 Phase 1 Benchmark Results
**Model Evaluated:** OmniPhysNet v3.2 (141-Bin 1-BPM Spectral-Harmonic + CHROM + ZOH SSM)
**Checkpoint(s):** `omniphys_v32_fold0.pt, omniphys_v32_fold1.pt, omniphys_v32_fold2.pt, omniphys_v32_fold3.pt, omniphys_v32_fold4.pt`
**Evaluation Cohort:** Sri Ramachandra Clinical (192 total; 47 unseen patient-disjoint val) + 8 unseen UBFC-rPPG subjects
**Timestamp:** 2026-12-04 03:08:14

## C1 - C7 Constraint Performance Matrix (Full Clinical Cohort)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **9.49** | 10.75 | 12.96 | 0.568 | 100.0% | 0.42 |
| **C1: Low Light (<=50 lux)** | **9.67** | 10.95 | 13.14 | 0.539 | 100.0% | 0.44 |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **9.95** | 11.18 | 13.63 | 0.510 | 100.0% | 0.42 |
| **C3: Motion & Bystanders** | **10.00** | 11.23 | 13.71 | 0.516 | 100.0% | 0.42 |
| **C4: Low Resolution (QVGA)** | **9.50** | 10.75 | 12.93 | 0.565 | 100.0% | 0.42 |
| **C5: Low FPS & Low Bitrate** | **9.63** | 11.03 | 13.35 | 0.554 | 100.0% | 0.43 |
| **C6: Aging Skin (55-77 yrs)** | **7.51** | 8.62 | 9.04 | 0.707 | 100.0% | 0.42 |
| **C7: Surgical Mask (>=40%)** | **10.04** | 11.34 | 13.62 | 0.484 | 100.0% | 0.42 |

## Held-Out Unseen Patient Clinical Validation Matrix (20% Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **9.99** | 10.99 | 12.81 | 0.415 | 100.0% |
| **C1: Low Light (<=50 lux)** | **10.86** | 11.45 | 14.11 | 0.238 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **10.49** | 11.19 | 13.51 | 0.312 | 100.0% |
| **C3: Motion & Bystanders** | **10.15** | 10.89 | 13.10 | 0.388 | 100.0% |
| **C4: Low Resolution (QVGA)** | **10.06** | 11.01 | 12.98 | 0.393 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **10.27** | 11.07 | 13.59 | 0.303 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **6.30** | 7.03 | 6.79 | 0.951 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **11.42** | 12.23 | 14.63 | 0.200 | 100.0% |

## Held-Out Unseen UBFC-rPPG Clean Lab Validation Matrix (20% Subject-Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **1.67** | 4.10 | 1.95 | 0.994 | 100.0% |
| **C1: Low Light (<=50 lux)** | **1.83** | 4.14 | 2.17 | 0.993 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **1.86** | 4.21 | 2.22 | 0.993 | 100.0% |
| **C3: Motion & Bystanders** | **1.78** | 4.11 | 2.10 | 0.994 | 100.0% |
| **C4: Low Resolution (QVGA)** | **1.67** | 4.12 | 1.96 | 0.994 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **1.68** | 4.09 | 1.97 | 0.994 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **2.28** | 4.50 | 2.58 | 0.990 | 100.0% |

## Held-Out Multi-Domain Real Split (MCD-rPPG + rppg_biases)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **6.57** | 9.70 | 9.32 | 0.588 | 100.0% |
| **C1: Low Light (<=50 lux)** | **6.65** | 9.99 | 9.51 | 0.635 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **6.44** | 9.55 | 8.99 | 0.614 | 100.0% |
| **C3: Motion & Bystanders** | **6.29** | 9.22 | 9.00 | 0.583 | 100.0% |
| **C4: Low Resolution (QVGA)** | **6.72** | 9.82 | 9.54 | 0.599 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **6.47** | 9.56 | 9.11 | 0.603 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **3.02** | 4.72 | 5.04 | 0.789 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **6.75** | 9.93 | 9.53 | 0.593 | 100.0% |

**Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** `0.46 BPM` (Full) | `0.50 BPM` (Held-Out Unseen Patients)