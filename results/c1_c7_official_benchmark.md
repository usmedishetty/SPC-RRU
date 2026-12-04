# Official IEEE SP Cup 2027 Phase 1 Benchmark Results
**Model Evaluated:** OmniPhysNet v4.1 (141-Bin 1-BPM Spectral-Harmonic + CHROM + ZOH SSM)
**Checkpoint(s):** `omniphys_v3_fold0.pt, omniphys_v3_fold1.pt, omniphys_v3_fold2.pt, omniphys_v3_fold3.pt, omniphys_v3_fold4.pt, omniphys_v33_fold0.pt, omniphys_v33_fold1.pt, omniphys_v33_fold2.pt, omniphys_v33_fold3.pt, omniphys_v33_fold4.pt, omniphys_v4_fold0.pt, omniphys_v4_fold1.pt, omniphys_v4_fold2.pt, omniphys_v4_fold3.pt, omniphys_v4_fold4.pt`
**Evaluation Cohort:** Sri Ramachandra Clinical (192 total; 47 unseen patient-disjoint val) + 8 unseen UBFC-rPPG subjects
**Timestamp:** 2026-12-04 07:02:31

## C1 - C7 Constraint Performance Matrix (Full Clinical Cohort)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **9.45** | 10.83 | 13.01 | 0.577 | 100.0% | 0.44 |
| **C1: Low Light (<=50 lux)** | **9.74** | 10.96 | 13.29 | 0.568 | 100.0% | 0.46 |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **9.71** | 11.11 | 13.40 | 0.546 | 100.0% | 0.44 |
| **C3: Motion & Bystanders** | **9.77** | 11.19 | 13.50 | 0.565 | 100.0% | 0.44 |
| **C4: Low Resolution (QVGA)** | **9.36** | 10.68 | 12.84 | 0.579 | 100.0% | 0.44 |
| **C5: Low FPS & Low Bitrate** | **9.55** | 11.05 | 13.21 | 0.584 | 100.0% | 0.45 |
| **C6: Aging Skin (55-77 yrs)** | **7.53** | 8.88 | 8.86 | 0.731 | 100.0% | 0.44 |
| **C7: Surgical Mask (>=40%)** | **9.77** | 11.28 | 13.34 | 0.535 | 100.0% | 0.44 |

## Held-Out Unseen Patient Clinical Validation Matrix (20% Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **9.76** | 10.60 | 12.91 | 0.408 | 100.0% |
| **C1: Low Light (<=50 lux)** | **9.69** | 10.94 | 13.24 | 0.381 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **9.78** | 10.76 | 13.13 | 0.388 | 100.0% |
| **C3: Motion & Bystanders** | **9.07** | 10.30 | 12.34 | 0.503 | 100.0% |
| **C4: Low Resolution (QVGA)** | **10.21** | 10.89 | 13.48 | 0.334 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **9.68** | 10.81 | 12.92 | 0.409 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **5.96** | 7.50 | 7.04 | 0.804 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **10.92** | 11.89 | 14.11 | 0.276 | 100.0% |

## Held-Out Unseen UBFC-rPPG Clean Lab Validation Matrix (20% Subject-Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **1.71** | 4.12 | 2.00 | 0.994 | 100.0% |
| **C1: Low Light (<=50 lux)** | **1.81** | 4.17 | 2.14 | 0.993 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **2.08** | 4.23 | 2.28 | 0.992 | 100.0% |
| **C3: Motion & Bystanders** | **1.80** | 4.11 | 2.11 | 0.993 | 100.0% |
| **C4: Low Resolution (QVGA)** | **1.71** | 4.14 | 2.01 | 0.994 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **1.75** | 4.11 | 2.03 | 0.994 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **2.31** | 4.56 | 2.62 | 0.990 | 100.0% |

## Held-Out Multi-Domain Real Split (MCD-rPPG + rppg_biases)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **5.96** | 9.49 | 9.01 | 0.582 | 100.0% |
| **C1: Low Light (<=50 lux)** | **5.99** | 9.56 | 8.89 | 0.621 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **5.83** | 9.30 | 8.69 | 0.609 | 100.0% |
| **C3: Motion & Bystanders** | **5.90** | 9.15 | 8.74 | 0.593 | 100.0% |
| **C4: Low Resolution (QVGA)** | **6.16** | 9.62 | 9.17 | 0.604 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **5.71** | 9.21 | 8.69 | 0.599 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **1.96** | 3.87 | 3.92 | 0.848 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **5.67** | 9.53 | 8.83 | 0.618 | 100.0% |

**Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** `0.26 BPM` (Full) | `0.02 BPM` (Held-Out Unseen Patients)