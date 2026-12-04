# Official IEEE SP Cup 2027 Phase 1 Benchmark Results
**Model Evaluated:** OmniPhysNet v5.3 (141-Bin 1-BPM Spectral-Harmonic + CHROM + ZOH SSM)
**Checkpoint(s):** `omniphys_v3_fold0.pt, omniphys_v3_fold1.pt, omniphys_v3_fold2.pt, omniphys_v3_fold3.pt, omniphys_v3_fold4.pt, omniphys_v33_fold0.pt, omniphys_v33_fold1.pt, omniphys_v33_fold2.pt, omniphys_v33_fold3.pt, omniphys_v33_fold4.pt, omniphys_v4_fold0.pt, omniphys_v4_fold1.pt, omniphys_v4_fold2.pt, omniphys_v4_fold3.pt, omniphys_v4_fold4.pt, omniphys_v5_fold0.pt, omniphys_v5_fold1.pt, omniphys_v5_fold2.pt, omniphys_v5_fold3.pt, omniphys_v5_fold4.pt, omniphys_v51_fold0.pt, omniphys_v51_fold1.pt, omniphys_v51_fold2.pt, omniphys_v51_fold3.pt, omniphys_v51_fold4.pt, omniphys_v52_fold0.pt, omniphys_v52_fold1.pt, omniphys_v52_fold2.pt, omniphys_v52_fold3.pt, omniphys_v52_fold4.pt`
**Evaluation Cohort:** Sri Ramachandra Clinical (192 total; 47 unseen patient-disjoint val) + 8 unseen UBFC-rPPG subjects
**Timestamp:** 2026-12-04 18:45:52

## C1 - C7 Constraint Performance Matrix (Full Clinical Cohort)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **9.39** | 10.79 | 12.70 | 0.607 | 100.0% | 0.55 |
| **C1: Low Light (<=50 lux)** | **9.57** | 10.87 | 13.10 | 0.578 | 100.0% | 0.57 |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **9.84** | 11.24 | 13.41 | 0.559 | 100.0% | 0.54 |
| **C3: Motion & Bystanders** | **9.50** | 11.07 | 13.21 | 0.599 | 100.0% | 0.54 |
| **C4: Low Resolution (QVGA)** | **9.06** | 10.47 | 12.25 | 0.631 | 100.0% | 0.55 |
| **C5: Low FPS & Low Bitrate** | **9.48** | 10.86 | 13.07 | 0.595 | 100.0% | 0.56 |
| **C6: Aging Skin (55-77 yrs)** | **7.31** | 8.78 | 8.79 | 0.730 | 100.0% | 0.55 |
| **C7: Surgical Mask (>=40%)** | **9.74** | 11.24 | 13.16 | 0.561 | 100.0% | 0.54 |

## Held-Out Unseen Patient Clinical Validation Matrix (20% Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **9.75** | 10.66 | 12.87 | 0.431 | 100.0% |
| **C1: Low Light (<=50 lux)** | **9.53** | 10.92 | 13.27 | 0.380 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **9.70** | 10.82 | 13.00 | 0.426 | 100.0% |
| **C3: Motion & Bystanders** | **9.04** | 10.28 | 12.55 | 0.479 | 100.0% |
| **C4: Low Resolution (QVGA)** | **9.85** | 10.70 | 13.03 | 0.408 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **9.49** | 10.62 | 12.90 | 0.433 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **5.58** | 7.21 | 6.75 | 0.857 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **11.36** | 12.30 | 14.61 | 0.225 | 100.0% |

## Held-Out Unseen UBFC-rPPG Clean Lab Validation Matrix (20% Subject-Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **1.72** | 4.09 | 2.01 | 0.994 | 100.0% |
| **C1: Low Light (<=50 lux)** | **1.78** | 4.13 | 2.09 | 0.993 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **1.75** | 4.16 | 2.03 | 0.994 | 100.0% |
| **C3: Motion & Bystanders** | **1.73** | 4.08 | 2.03 | 0.994 | 100.0% |
| **C4: Low Resolution (QVGA)** | **1.68** | 4.09 | 1.97 | 0.994 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **1.69** | 4.07 | 1.98 | 0.994 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **2.34** | 4.55 | 2.67 | 0.989 | 100.0% |

## Held-Out Multi-Domain Real Split (MCD-rPPG + rppg_biases)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **5.52** | 9.31 | 8.79 | 0.598 | 100.0% |
| **C1: Low Light (<=50 lux)** | **5.70** | 9.37 | 8.36 | 0.668 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **5.41** | 9.14 | 8.46 | 0.623 | 100.0% |
| **C3: Motion & Bystanders** | **5.76** | 8.95 | 8.57 | 0.582 | 100.0% |
| **C4: Low Resolution (QVGA)** | **5.48** | 9.47 | 8.73 | 0.619 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **5.48** | 9.18 | 8.57 | 0.597 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **1.31** | 3.58 | 2.23 | 0.954 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **5.75** | 9.42 | 8.85 | 0.574 | 100.0% |

**Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** `0.45 BPM` (Full) | `0.05 BPM` (Held-Out Unseen Patients)