# Official IEEE SP Cup 2027 Phase 1 Benchmark Results
**Model Evaluated:** OmniPhysNet v3.1 (141-Bin 1-BPM Spectral-Harmonic + CHROM + ZOH SSM)
**Checkpoint(s):** `omniphys_v3_fold0.pt, omniphys_v3_fold1.pt, omniphys_v3_fold2.pt, omniphys_v3_fold3.pt, omniphys_v3_fold4.pt`
**Evaluation Cohort:** Sri Ramachandra Clinical (192 total; 47 unseen patient-disjoint val) + 8 unseen UBFC-rPPG subjects
**Timestamp:** 2026-12-04 00:37:43

## C1 - C7 Constraint Performance Matrix (Full Clinical Cohort)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **8.42** | 9.54 | 11.29 | 0.729 | 100.0% | 0.42 |
| **C1: Low Light (<=50 lux)** | **9.54** | 10.69 | 12.92 | 0.640 | 100.0% | 0.43 |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **9.07** | 10.37 | 12.13 | 0.680 | 100.0% | 0.42 |
| **C3: Motion & Bystanders** | **9.06** | 10.22 | 12.31 | 0.669 | 100.0% | 0.42 |
| **C4: Low Resolution (QVGA)** | **8.22** | 9.43 | 11.15 | 0.722 | 100.0% | 0.42 |
| **C5: Low FPS & Low Bitrate** | **8.86** | 10.12 | 12.00 | 0.702 | 100.0% | 0.43 |
| **C6: Aging Skin (55-77 yrs)** | **7.62** | 8.81 | 9.64 | 0.661 | 100.0% | 0.42 |
| **C7: Surgical Mask (>=40%)** | **9.01** | 10.13 | 11.93 | 0.674 | 100.0% | 0.42 |

## Held-Out Unseen Patient Clinical Validation Matrix (20% Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **10.21** | 11.07 | 13.12 | 0.415 | 100.0% |
| **C1: Low Light (<=50 lux)** | **10.07** | 11.28 | 13.74 | 0.351 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **10.14** | 11.10 | 13.08 | 0.426 | 100.0% |
| **C3: Motion & Bystanders** | **10.28** | 11.09 | 13.44 | 0.394 | 100.0% |
| **C4: Low Resolution (QVGA)** | **10.60** | 11.15 | 13.55 | 0.329 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **10.06** | 11.07 | 13.16 | 0.452 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **7.17** | 8.01 | 9.42 | 0.524 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **11.57** | 12.33 | 14.29 | 0.268 | 100.0% |

## Held-Out Unseen UBFC-rPPG Clean Lab Validation Matrix (20% Subject-Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **1.98** | 4.25 | 2.37 | 0.992 | 100.0% |
| **C1: Low Light (<=50 lux)** | **2.14** | 4.33 | 2.57 | 0.990 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **2.10** | 4.46 | 2.57 | 0.991 | 100.0% |
| **C3: Motion & Bystanders** | **2.07** | 4.26 | 2.47 | 0.991 | 100.0% |
| **C4: Low Resolution (QVGA)** | **1.98** | 4.25 | 2.37 | 0.992 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **2.13** | 4.27 | 2.57 | 0.990 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **3.07** | 5.04 | 3.62 | 0.981 | 100.0% |

## Held-Out Multi-Domain Real Split (MCD-rPPG + rppg_biases)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **5.21** | 8.30 | 7.71 | 0.646 | 100.0% |
| **C1: Low Light (<=50 lux)** | **4.95** | 8.01 | 7.46 | 0.650 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **5.35** | 8.53 | 7.99 | 0.621 | 100.0% |
| **C3: Motion & Bystanders** | **5.39** | 8.20 | 7.64 | 0.637 | 100.0% |
| **C4: Low Resolution (QVGA)** | **5.03** | 8.25 | 7.43 | 0.683 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **5.11** | 8.11 | 7.68 | 0.635 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **1.11** | 3.22 | 2.12 | 0.950 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **5.65** | 8.47 | 8.25 | 0.558 | 100.0% |

**Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** `0.65 BPM` (Full) | `0.07 BPM` (Held-Out Unseen Patients)