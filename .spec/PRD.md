# Product Requirements Document (PRD)
## FaceVitals (`OmniPhysNet v5.3`) — 2027 IEEE Signal Processing Cup

**Team:** FemtoSecSazz (`Team ID: 28898`)  
**Repository:** `https://github.com/usmedishetty/SPC-RRU`

---

## 1. Objective

FaceVitals extracts contactless pulse waveform (BVP) and heart rate (HR) from standard RGB facial video in Round 1, with extension points for SpO₂ (Round 2) and blood pressure (Round 3). Inference relies solely on RGB camera frames and camera-observable metadata under all seven competition constraints (**C1–C7**):

| ID | Constraint | Requirement | Implementation Module |
| :--- | :--- | :--- | :--- |
| **C1** | Low Light ($\le 50\text{ lux}$) | Enhance dim frames without altering R:G:B chrominance ratios | `src/preprocessing/retinex.py` |
| **C2** | Skin Tone & Vitiligo | Fair performance across Fitzpatrick I–VI and patchy skin; no YCrCb color thresholds | `src/preprocessing/ita.py` |
| **C3** | Multi-Face & Motion | Lock target face, reject bystanders, bound HR jumps | `src/preprocessing/face_tracker.py` |
| **C4** | Low Resolution | Maintain accuracy on VGA (`640x480`) and QVGA (`320x240`) streams | `src/preprocessing/degradation.py` |
| **C5** | Low Bitrate & FPS ($\le 10\text{ fps}$) | Variable $\Delta t$ state-space dynamics and GOP flicker suppression | `src/models/trace_student.py`, `src/classical/filter_bank.py` |
| **C6** | Aging Skin (`55–77` yrs) | Separate hemodynamic pulse features from static wrinkle texture | `src/models/omniphys.py` |
| **C7** | Lower-Face Masks ($\ge 40\%$) | Zero covered cheek regions and reweight upper-face zones | `src/preprocessing/occlusion.py` |

---

## 2. Competition Phases & Deliverables

1. **Round 1 (Current):** Continuous HR extraction + BVP trace exported in `.mat` (MATLAB v7.3), CSVs (`processed_output.csv`, `reference_signal.csv`, `Subject*_HR.csv`), and video demos (`target_video.mp4`, `evm_pulse_amplified_demo.mp4`), via `process_round1.py` and `process_round1.m`.
2. **Round 2 (Planned):** Joint HR + SpO₂ prediction regularized by `DifferentiableKubelkaMunkPrior`.
3. **Round 3 (Planned):** Full HR + SpO₂ + BP (`DifferentiableWindkesselPrior`) with embedded deployment.

---

## 3. Verified Round 1 Performance Targets (`results/c1_c7_official_benchmark.json`)

- **UBFC-rPPG (8 held-out subjects):** `1.72 BPM` MAE (`r = 0.994`); `2.34 BPM` (`r = 0.989`) under C7 masks.
- **Sri Ramachandra Clinical Cohort (47 held-out unseen patients):** `9.75 BPM` Baseline MAE (`r = 0.431`), `9.29 BPM` C1–C7 mean, `5.58 BPM` aging C6 (`r = 0.857`), `0.05 BPM` Fitzpatrick fairness gap (`9.39 BPM` full 192-patient cohort).
- **Multi-Domain Held-Out (`MCD-rPPG + rppg_biases`, 38 unseen recordings):** `5.52 BPM` MAE (`1.31 BPM` aging C6, `r = 0.954`).
- **End-to-End Export (`subject13`, 450 frames @ 29.8 fps):** `3.74 BPM` MAE, `100.0%` CRLB 95% coverage, `13.81 ms` p95 frame latency.
