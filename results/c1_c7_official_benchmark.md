# Official IEEE SP Cup 2027 Phase 1 Benchmark Results
**Model Evaluated:** OmniPhysNet v2 (Cross-Zone Vascular & Spectral-Harmonic ZOH ODE)
**Checkpoint(s):** `omniphys_v2_fold0.pt, omniphys_v2_fold1.pt, omniphys_v2_fold2.pt`
**Evaluation Cohort:** Sri Ramachandra Clinical (192 total; 47 unseen patient-disjoint val) + 8 unseen UBFC-rPPG subjects
**Timestamp:** 2026-12-03 19:26:40

## C1 - C7 Constraint Performance Matrix (Full Clinical Cohort)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **7.82** | 8.67 | 10.40 | 0.759 | 100.0% | 0.51 |
| **C1: Low Light (<=50 lux)** | **8.31** | 9.20 | 11.14 | 0.718 | 100.0% | 0.52 |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **8.23** | 9.30 | 11.07 | 0.709 | 100.0% | 0.49 |
| **C3: Motion & Bystanders** | **8.80** | 9.97 | 12.06 | 0.702 | 100.0% | 0.50 |
| **C4: Low Resolution (QVGA)** | **7.97** | 8.78 | 10.60 | 0.744 | 100.0% | 0.51 |
| **C5: Low FPS & Low Bitrate** | **8.44** | 9.33 | 11.40 | 0.703 | 100.0% | 0.51 |
| **C6: Aging Skin (55-77 yrs)** | **6.46** | 7.44 | 7.59 | 0.839 | 100.0% | 0.51 |
| **C7: Surgical Mask (>=40%)** | **8.76** | 9.58 | 11.31 | 0.709 | 100.0% | 0.51 |

## Held-Out Unseen Patient Clinical Validation Matrix (20% Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **12.11** | 12.58 | 14.54 | 0.168 | 100.0% |
| **C1: Low Light (<=50 lux)** | **11.60** | 12.41 | 14.30 | 0.199 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **12.41** | 12.86 | 15.24 | 0.094 | 100.0% |
| **C3: Motion & Bystanders** | **10.98** | 12.43 | 14.20 | 0.337 | 100.0% |
| **C4: Low Resolution (QVGA)** | **12.49** | 12.66 | 15.01 | 0.106 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **12.53** | 13.12 | 15.63 | -0.026 | 100.0% |
| **C6: Aging Skin (55-77 yrs)** | **8.59** | 8.91 | 9.14 | 0.869 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **12.19** | 12.73 | 14.78 | 0.111 | 100.0% |

## Held-Out Unseen UBFC-rPPG Clean Lab Validation Matrix (20% Subject-Disjoint Split)

| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Ideal)** | **2.20** | 4.43 | 2.77 | 0.991 | 100.0% |
| **C1: Low Light (<=50 lux)** | **2.29** | 4.44 | 2.88 | 0.991 | 100.0% |
| **C2: Dark Skin (Fitzpatrick V-VI)** | **5.63** | 7.71 | 11.35 | 0.867 | 100.0% |
| **C3: Motion & Bystanders** | **2.13** | 4.45 | 2.77 | 0.992 | 100.0% |
| **C4: Low Resolution (QVGA)** | **2.19** | 4.45 | 2.77 | 0.991 | 100.0% |
| **C5: Low FPS & Low Bitrate** | **2.20** | 4.32 | 2.68 | 0.992 | 100.0% |
| **C7: Surgical Mask (>=40%)** | **3.07** | 5.23 | 3.96 | 0.979 | 100.0% |

**Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** `0.41 BPM` (Full) | `0.30 BPM` (Held-Out Unseen Patients)