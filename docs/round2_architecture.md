# Round 2 Architecture & Execution Plan — v3 (`docs/round2_architecture.md`)

**Date:** 2026-12-24 (v2: 2026-12-21)  
**Revision:** **v3 — SpO₂ head redesigned; Round 1 heart rate untouched. Replaces v2 §§1.3, 2, 6 and 7, with matching edits in §§1.2, 1.4, 3, 9 and 10. v2 stays in git history (`66108fb`).**  
**Phase:** Approved Phase 1 → **Handing off implementation to the RTX 4070 host session**  
**Execution Split:** Development, data download, training, evaluation, and benchmarking happen on the **RTX 4070 host** (where datasets live). The **laptop is for editing/planning only**.  
**System:** **RAC-Net v3** (*rPPG-Anchored Coupled Network*) extending read-only Round 1 `OmniPhysNet v5.3`  
**Round 1 Pin:** `HEAD = e865b878cd6caa525c5cc4110892f2c57bf76220` (106-path immutability SHA-256 `df6f3888f9bedac932f289f3c0c1170314c93011e65b783302d9df2f1ab57dc0`; see §1.4)  
**Official Spec:** `2027-SP-Cup-Official-Document-FaceVitals.pdf` (SHA-256 `57B4CE6C2A2BEB255757B7097106687A56561ACF38446335E2E2EE7F7815CD55`)  
**Deadline:** **16 January 2027** (26 days from 2026-12-21; confirm exact portal cut-off time and timezone)

> **Data-link handling:** The Google Drive dataset link is **intentionally NOT written into any file in this repository**. It will be supplied directly during the RTX 4070 session and stored only in a git-ignored local config outside version control.
> **What changed from v2**
> - The SpO₂ head now reads the raw colour traces of all 8 zones through a small network (14,532 parameters per head) instead of summary numbers only.
> - The ratio path pools pulse sizes first and divides last. The third ratio is `(B−R)/(G−R)` instead of `G/B`.
> - Heart rate, entropy, confidence, ITA and lux are no longer SpO₂ inputs. Retinex stays out of the SpO₂ path.
> - Cut: transformer head, Stage 3 joint fine-tuning, hidden-feature tap, conformal intervals, optics prior.
> - Acceptance gates: one pooled skill test plus a paired test per constraint, instead of `MAE < 1.0%` and skill on every slice.
> - Code: [`round2/train_spo2_v3.py`](../round2/train_spo2_v3.py). **So far it has been tested on simulated recordings only (§7.1).**

> *(All five team edits **a–e** have been incorporated into §§1.3, 2, 4, 7, 9, and 10 below.)*

---

## 1. Mission, Profiles, Frozen Tolerances & Immutability

### 1.1 Mission
Extend read-only Round 1 (`OmniPhysNet v5.3`) into a **joint, RGB-only, real-time-capable HR + SpO₂** pipeline with one-directional physiological coupling (**HR → SpO₂**; SpO₂ never alters HR output) and a typed **BP stub** for Round 3. Round 1 tracked files at repo root remain **100% read-only** (including root `.gitignore`; Round 2 ignores belong in `round2/.gitignore`).

### 1.2 Deployment & Evaluation Profiles (Accuracy + Latency Reported for Each)
| Profile | Stack | Target Hardware | Target Speed |
|---|---|---|---|
| **`P-Full`** | Full 30-fold `v5.3` HR + SpO₂ v3 heads (5 folds × 3 seeds) + trailing 30–60 s pooling (`process_round2.py`) | RTX 4070 GPU | Max-accuracy reference |
| **`P-Edge`** | 5-fold `v5` generation **or** single canonical fold + 5 SpO₂ heads via ONNX Runtime *(chosen from M0 Pi timings)* | Raspberry Pi / CPU | **RTF ≤ 0.5** |
| **`P-Classical`** | Standalone **`process_round2.m`** (zero Python/NN dependency: face detection & zone traces as in Round 1, POS HR + Welch comb, pooled-ratio SpO₂ (Path A v3) using coefficients exported from Python `round2/export/pathA_coeffs.mat`, `-v7.3` `.mat` + CSV) | MATLAB (no Python) | Classical path / parity check |

*The IEEE report MUST explicitly state that `process_round2.m` is the classical path, not full RAC-Net v3.*

### 1.3 Frozen Tolerances (Fixed Before Any Test-Set Run)
Every reported figure must come from a logged run (`config`, `seed`, `git_hash`, `split_file`). Report bad results unfiltered.

| Criterion | Metric | Frozen Target / Bar | Notes |
|---|---|---|---|
| **HR Non-Regression** | MAE, RMSE, Pearson *r* on identical subject-wise test windows vs. Round 1 **per claimed slice** | MAE & RMSE ≤ **+3.0% rel**; Pearson *r* drop ≤ **0.02 abs** (and ≥ `0.97 × r_R1`) **per slice** | **Explicit caveat:** HR `MAE < 1 BPM` is **NOT** expected on clinical data (Round 1 held-out clinical baseline = `9.75 BPM`, `r=0.431`), and the IEEE report **must state this explicitly**. |
| **Parity Tolerance** *(edit d)* | Round 1 passthrough HR & normalized waveform | **`1e-5` same device & precision**; cross-device **FP32** (GPU / CPU / Pi / ONNX): **`1e-3` BPM** HR & **`1e-3`** normalized waveform (and **`1e-2` BPM** max diff if FP16/quantized, logged separately) | Verify per-device parity in M1 and cross-device/ONNX/Pi parity by M2/M4 |
| **SpO₂ Primary (v3)** | Pooled out-of-fold skill on **clean** recordings, `skill = 1 − MAE_model / MAE_median`, each source against its own training-fold median | 95% subject-cluster bootstrap CI lower bound **`> 0.0`** **AND** better than the pulse-rate-only control | One value per recording. `MAE < 1.0%` is **not** a gate: always guessing the average already gives 0.98 on MCD-rPPG ([paper](https://arxiv.org/abs/2508.17924)) |
| **SpO₂ per constraint (v3)** | Added error vs. the clean copy of the same session (paired) | Upper end of the 95% CI **`< 0.2` points** for every claimed constraint | Replaces per-slice skill. In simulation a model with true `r = 0.4` passed per-slice skill on 47 degraded recordings only 7% of the time |
| **SpO₂ Context** | RMSE (%), Pearson *r*, Bias, ARMS (%) | Report all; reference **ARMS ≤ 3.0%** | Quote ISO 80601-2-61 *as context only, NOT certification* |
| **SpO₂ Shortcut Control (v3)** | Linear model on pulse rate alone, same folds | Reported beside every skill figure | MCD is filmed before and after exercise, so pulse rate can stand in for SpO₂ |
| **Fairness (C2)** | Per-Fitzpatrick-type (I–VI) & ITA-bin MAE vs. pooled mean | Within **±25% rel** of pooled MAE (small-`n` noise floor: `±0.15%` SpO₂ / `±1.5 BPM` HR) | Report `Δ_Fitz = max_g − min_g` and `(n_subjects, n_windows)` per bin; flag `n < 5` as underpowered |
| **Sensitivity Probe** | R vs. B pulsatile AC scaling on real windows | Higher R/B → **lower** predicted SpO₂ with sensible negative slope | Otherwise explicitly flag as **mean collapse** |
| **Risk–Coverage** | MAE vs. coverage fraction sorted by SQI / `σ` | Always plotted/tabulated beside **100%-coverage unconditional metrics** | Both HR and SpO₂ |
| **Efficiency** | Params, MACs, latency, peak RAM, RTF | New params ≤ **250k** (passes 2.5× against *both* 1-fold `292,379` & 30-fold `8,771,370`) | Measured Round 1: `292,379` / fold, `8,771,370` total (`v5.3`, 30 folds) |

### 1.4 Claimed Constraints (Tiered) & Round 1 Immutability Definition

**Tiered Constraint Claims (all 7 claimed; real vs. emulated evidence MUST be labelled on every table/figure):**

| Tier | Constraints | Evaluation Depth | Evidence Label |
|---|---|---|---|
| **Full evaluation** | **C1** (low light ≤ 50 lux), **C2** (Fitzpatrick I–VI / ITA / vitiligo), **C4** (VGA/QVGA), **C5** (≤ 10 fps, ≤ 500 kbps), **C7** (≥ 40% lower-face mask) | Full raw-video degradation matrix (C2 on real stratified subjects), SpO₂ paired added-error test (`< 0.2` points), HR per-slice non-regression, risk–coverage, bootstrap CIs | `C2` = **real** (ITA-verified); `C1`, `C4`, `C5`, `C7` = **emulated** (unless real constrained captures added) |
| **Lighter evaluation** | **C3** (multi-person / motion), **C6** (aging skin **60–70+**) | Targeted evaluation: `C3` 2-face composite target-lock & contamination spot-suite + motion slice; `C6` real **`60–70+`** reported separately from `55–59` (+ supplementary `imfilter` stress) | Real `60–70+` subjects = **real** (flag small `n`!); `C3` composites & `imfilter` aging = **emulated** |

**Round 1 Immutability Test (106-path definition — locks Round 1 `docs/assets/*.png`):**  
The repo root tree SHA (`1c79b150f4a6f7166385ee94571c2c0a20848edb`) changes as soon as `docs/` or `round2/` exist. **THE canonical Round 1 immutability definition** is the SHA-256 over the `git ls-tree -r` entries for all **106** Round 1 tracked paths at commit `e865b878cd6caa525c5cc4110892f2c57bf76220` — **including Round 1's 11 `docs/assets/*.png` files**, and excluding **only** Round 2 additions (`docs/round2_recon.md`, `docs/round2_architecture.md`, `docs/official/`, and `round2/`), asserted identical against `HEAD`:
- **Canonical 106-path SHA-256:** `df6f3888f9bedac932f289f3c0c1170314c93011e65b783302d9df2f1ab57dc0`
- Plus verify SHA-256 checksums for all **30 Round 1 `.pt` checkpoints + YuNet ONNX (31 weight files)**.

---

## 2. RAC-Net v3 Architecture *(supersedes v2 §2)*

```text
RGB video frames + real timestamps
   │
   ├──► (A) ROUND 1 HEART RATE PATH: UNCHANGED
   │        Round 1's own tracker setting → c28 → 30 frozen folds (read-only) → HR
   │        └──► pulse waveform (anchor)
   │             training recordings: ONLY folds that never trained on that person
   │             held-out recordings: all 30 folds
   │                                   │
   └──► (B) SpO₂ PATH                  │
        YuNet tracker → 8 zones → mean RGB per frame (un-bandpassed)
        flag zones that are lost (stored as 0) or clipped (≥ 250)
        sRGB → linear light
        DC = level below 0.3 Hz;  x = C / DC − 1;  band-pass 0.65–3.2 Hz
        resample to 15 Hz, 10 s windows → x [N, K, 8, 3, 150]
                                       │
          ┌────────────────────────────┴───────────┐
          ▼                                        ▼
   POOLED RATIOS (Path A v3)               TRACE NETWORK (new)
   slope β of each colour on the anchor    input per zone: R, G, B + anchor [4, 150]
   zone weight = softmax(net(R² of fit))   Conv1d 4→24→32→32, kernel 7, stride 2
   pool β·β over zones AND windows,        shared by all zones, mean over time
   divide last: R/B, R/G, (B−R)/(G−R)      same zone weights → 32 numbers
          └────────────────────┬───────────────────┘
                               ▼
        OUTPUT: training median of the source + Linear 35→16→1 (starts at 0)
        SPREAD: separate Linear 35→8→1, gradient detached from the SpO₂ value
                               ▼
        average of heads (5 folds × 3 seeds), pooled over the last 30–60 s when streaming
```

**Default tracker setting (heart rate must not move):** path A keeps the tracker setting that Round 1 was submitted with (`process_round1.py` runs without YuNet). YuNet is used for path B only. Turning YuNet on for heart rate changes the network's input, and therefore the numbers, even though the weights are identical. If the team wants that, re-run the locked heart rate test and report it as a Round 2 result.

### 2.1 Explicit Physics Caveat
RGB cameras lack an NIR (940 nm) channel; visible-band reference-regression RoR (`R/B`, `R/G`, `G/B`) is a **weak, device-, illuminant-, and melanin-dependent approximation** of Beer–Lambert arterial oxygen saturation. Treat Path A strictly as a calibrated prior, never optical ground truth.

### 2.2 OOF Anchors, Inputs & Capacity
1. **What crosses from Round 1 to SpO₂:** the pulse `waveform` only. `zone_weights`, `spec_logits`, `bin_logits`, `wave_logits`, `wave_entropy`, `mix_conf`, `unc` and the HR value are **not** SpO₂ inputs, because they carry pulse rate and exercise state.
2. **Out-of-fold (OOF) anchors:** Round 1 (`scripts/train_clinical_omniphys.py:784-801`) partitions each cohort inside `tr_pool` deterministically via `_split_within_pool(pool_files, fold_idx, n_folds=5)` (`dom_seed = 777 + sum(ord(ch)*(i+1))`). For any recording in `tr_pool`, construct the anchor **only** from Round 1 folds that did **not** train on it (checked per generation pool: `v3.1/v5.1/v5.2` 361-rec core, `v3.3` 980, `v4` 1,280, `v5` 1,983). Held-out recordings (93 locked subjects) use all 30 folds. **Unit-test zero train-subject overlap.**
3. **Capacity (switch after the label count):**
   - **Fewer than about 100 people with a measured SpO₂:** `--parts ratios` only. In simulation the full head trained on 60 people did worse than the median under heavy noise.
   - **About 100 or more:** ratios + trace network, 14,532 parameters per head (15 heads = 217,980, under the 250k cap).
   - The cut-off of 100 is a judgement between the 60 and 150 people tested, not a measured threshold.

### 2.3 Standalone MATLAB Path (`process_round2.m`)
- Ship **`process_round2.py`** (full RAC-Net v3) **AND** a **standalone `process_round2.m`** with **zero Python dependency** (mirrors Round 1): face detection and 8-zone raw un-bandpassed RGB traces as in Round 1, POS HR + Welch comb, **Path A v3 pooled-ratio SpO₂** (robust affine fit on the three pooled ratios) loading coefficients exported from Python (`round2/export/pathA_coeffs.mat`), pooled over the last 30–60 s, writing **`-v7.3` `.mat`** + CSV.
- **Report MUST state that `process_round2.m` is the classical path.**
- **Same Path A spec in both languages** + parity test on shared ROI traces (`test_pathA_parity.m`, run wherever MATLAB is available).

### 2.4 Round 1 Bugs Fixed Inside `round2/` (Round 1 Untouched)
1. Raw un-bandpassed linear RGB for Path A (all 8 zones incl. `right_cheek`) — fixes `omniphys.py:638-646` zero-mean DC bug.
2. `yunet_model_path` enabled **for the SpO₂ path only** (`process_round1.py:127` runs without it; see the tracker note in §2).
3. True HDF5 **v7.3** `.mat` via `h5py` with MATLAB 512-byte userblock — fixes `mat_exporter.py:138,197` (confirmed classic v5).
4. Actual decimated `fps` passed to GOP notch (causal option for streaming) — fixes `train_clinical_omniphys.py:126`.
5. SpO₂ labels come from the original tables, never from the caches; missing labels stay blank in `labels.csv`. This hard-blocks hardcoded `98.0` placeholders in UBFC-2, `rppg_biases`, and NaN defaults.
6. Float64 D65 `rgb2lab` (`ita_f64`) matching MATLAB `rgb2lab`.
7. Lost zones stored as `[0, 0, 0]` by the clinical cache are flagged and excluded.
8. Zero biometric leak into HR or SpO₂ inputs.

---

## 3. Interface Contract (`round2/models/interface.py`)

Frozen dataclass `RACNetOutput`:
- `hr_bpm: float32 [B]` (`[42, 180]`), `hr_conf: float32 [B]` (`[0, 1]`, Stage 1 calibrated)
- `rppg_anchor: dict` (`waveform [B, T]`, `f0_hz [B]`, `harm_ratio [B]`, `phase [B, T]`, `snr_db [B]`, `source [B]` enum `{0=oof_omni, 1=lozo_pos, 2=chrom, 3=zero}`)
- `spo2_ror: float32 [B]` (`[70, 100]`), `spo2_ratios: float32 [B, 3]` (`[R/B, R/G, (B−R)/(G−R)]`, pooled)
- `spo2_prelim: float32 [B]` (`[70, 100]`), `spo2_final: float32 [B]` (`[70, 100]`)
- `spo2_sigma: float32 [B]` (`sqrt(σ_alea² + σ_epist²) ≥ σ_min`), `spo2_sigma_epist: float32 [B]`, `spo2_sigma_alea: float32 [B]`
- `sqi_hr: float32 [B]`, `sqi_spo2: float32 [B]` (`[0, 1]`)
- `flags: int32 [B]` bitmask (`LOW_QUALITY=1, MASKED_C7=2, LOW_LIGHT_C1=4, LOW_FPS_C5=8, AE_STEP=16, SATURATED=32, ANCHOR_FALLBACK=64, INNOV_GATED=128, TARGET_LOST=256, SPO2_PRIOR_ONLY=512, COLLAPSE_WARN=1024`)
- `bp_stub: None` (`enable_bp: false`)

Time axis: causal window **end** `t_end_s` online (`predict_stream`); `(t_start_s, t_end_s, t_center_s)` offline.

---

## 4. Data Handling, Compliance & Splits

- **No Google Drive link in git:** The dataset link is **NOT written into any file in the repo**. It will be provided directly during the RTX 4070 session, downloaded **outside the repo**, and referenced only via a git-ignored local config.
- **Checksum manifest:** SHA-256 + byte size for every downloaded file, stored locally outside git; only aggregate counts/bytes are logged.
- **Aggregate-only auditing:** Audit scripts print **aggregates only** (counts, quantiles, ranges, variance, sentinel/dropout rates, Fitzpatrick/age bins) — **zero row-level patient IDs, ages, vitals, or subject filenames** in logs or chat.
- **Never upload clinical data anywhere** (no third-party cloud/Colab/APIs). Exclude UBFC subjects `21` and `27` from all visuals/demos/submission videos.
- **Label alignment & cleaning (train/eval only):** timestamp alignment, common grid resampling, PPG-vs-rPPG lag estimation (**never at inference**), oximeter averaging-horizon matching, drop `0`/`127`/`NaN`/probe-off sentinels, clip `[0, 100]`, log fraction removed.
- **Windowing:** HR `10 s`; SpO₂ `10 / 20 / 30 s` (50% overlap) + causal evidence accumulation logged at **`10 / 20 / 30 / 60 s`**.
- **Splits:** Round 1's **93 held-out recordings** locked untouched as final test. Stratified subject-level 5-fold CV inside `tr_pool` SpO₂-labelled subjects (Fitzpatrick/ITA bin, age band, site). All augmented/degraded copies stay in source video's fold. Commit split hashes/counts only (salted opaque IDs for Sri Ramachandra if needed).

---

## 5. Degradations (`round2/degradations/`, Deterministic, Unit-Tested)

Mirror PDF MATLAB recipes; label emulated lux as **emulated** (not measured):
- **C1 (Full, emulated):** linear-light gain (`≤ 50 lux`) + Poisson shot (and optional Gaussian read noise).
- **C4 (Full, emulated):** bicubic resize to `640×480` (VGA) and `320×240` (QVGA).
- **C5 (Full, emulated):** decimation `≤ 10 fps` + `ffmpeg` H.264/MPEG-4 `≤ 500 kbps` + true `Δt`.
- **C7 (Full, emulated):** landmark/box-aligned opaque polygon over `≥ 40%` lower face (randomized colors in train).
- **C3 (Lighter, emulated):** 2-face composite videos (side-by-side + inset) + motion slice.
- **C6 (Lighter, real primary + emulated supp.):** real subjects **`60–70+`** separate from `55–59`; `imfilter` micro-texture perturbation supplementary only.

---

## 6. Training (v3)

Defaults of `round2/train_spo2_v3.py`, which reads the existing cached `.npz` files.

| Setting | Value |
|---|---|
| Main loss | Smooth L1 (`β = 0.5`) on one value per recording |
| Extra losses | Camera / copy agreement `0.3`, pulse waveform `0.1` (best Pearson within ±0.5 s), spread `0.1` (cannot move the SpO₂ value) |
| Optimiser | AdamW, weight decay `0.01`, one-cycle peak LR `0.006`, 600 steps, EMA `0.98` |
| Batch | 32 sessions × 2 views × 3 windows; sources drawn by 1/√count so MCD does not drown clinical |
| Augmentation | Time reversal, hidden cheeks (C7), zone dropout, band-limited sensor/codec noise |
| Model choice | Last step of a fixed schedule, 5 subject-wise folds × 3 seeds, **no early stopping on the scored fold** |
| Off on purpose | Label rebalancing (raised MAE in simulation), frame-difference input (removes DC) |

**`labels.csv` columns:** `file, subject, session, source, spo2, condition, anchor`. Synchronised cameras and degraded copies share one `session`. The file stays outside git.

**Order of runs**
1. Take SpO₂ from the original MCD and clinical tables; leave unknown values blank (the caches store `98.0`).
2. Build `labels.csv` without the 93 locked recordings and without any other recording of the same people.
3. Export the out-of-fold Round 1 pulse per recording (`.npy`, video frame rate).
4. `python round2/train_spo2_v3.py --selftest`
5. Clean recordings: `--parts ratios`, then `--parts network`, then both.
6. Add C1/C4/C5/C7 copies made from **raw video**, with `condition` filled in. The caches were made from clean video only.
7. Freeze, then open the locked set **once**: `--labels locked.csv --apply <run folder>`.

**HR confidence head (optional, from v2 Stage 1):** may be trained on out-of-fold windows. It never changes the HR value. Stage 3 joint fine-tuning is **cut**, so no step in Round 2 can modify Round 1 weights.

---

## 7. Evaluation Protocol, Ablations & Optional Items

- **Metrics:** HR (BPM) & SpO₂ (%): MAE, RMSE, Pearson *r*, bias, repeated-measures Bland–Altman, uncertainty coverage, **ARMS**, **skill vs. train-fold median** (95% subject-cluster bootstrap CI, `n_boot ≥ 2000`). **Scalar-per-recording SpO₂ labels are evaluated at recording level; oracle per-subject constant & within-subject *r* are used ONLY on time-series labels (UBFC-1)** *(edit b)*.
- **Mandatory diagnostics:**
  1. **Risk–coverage curves** (MAE vs. coverage by SQI / `σ_total`) for **HR and SpO₂**, always beside unconditional (100%) metrics.
  2. **Sensitivity probe** (scale R vs. B pulsatile AC amplitude in real windows; require negative slope, else flag mean collapse).
  3. **MAE vs. observation length** (`10 / 20 / 30 / 60 s`) as more windows are pooled.
  4. **Profiles table:** `P-Full`, `P-Edge`, `P-Classical` (accuracy + latency + RTF + params + MACs).
- **Ablations:** Median · pulse-rate-only control · ratios only (`--parts ratios`) · trace network only (`--parts network`) · both · no camera agreement (`--agree 0`) · no waveform loss (`--wave 0`) · anchor source (OOF ensemble wave, POS). Per-window vs. pooled output, if time allows.
- **Optional (cut first):** HR fusion with classical Welch HR under HR guard.

### 7.1 Design tests behind v3 (simulated recordings, not team data)

Skill = percentage cut in error vs. always guessing the median. Mean of three repeats, 400 unseen simulated people. Read the ranking, not the absolute values.

| SpO₂ head | Trained on | Moderate noise | Heavy noise |
|---|---|---:|---:|
| Ratio per zone, then median (v2 style) | 400 people | 5.4% | 0.7% |
| Pooled ratios | 400 | 5.3% | 0.6% |
| Pooled ratios + `(B−R)/(G−R)` | 400 | 10.9% | 2.3% |
| Trace network alone | 400 | 27.5% | 5.6% |
| **Ratios + trace network (v3)** | 400 | **28.9%** | **5.4%** |
| v3 + camera agreement | 400 | 28.2% | 6.1% |
| v3 + agreement + label rebalancing | 400 | 24.8% | 2.0% |
| Pooled ratios + `(B−R)/(G−R)` | 60 | 9.4% | 1.7% |
| v3 + camera agreement | 60 | 8.6% | −13.6% |

Full script on new simulated files: 400 people with a signal 16.2% (95% CI 10.8 to 20.5); 400 people with **no** signal −2.8% (−8.1 to 1.6); 150 people with a signal 10.0% (−2.1 to 18.9).

**Not tested:** the waveform loss, 30–60 s pooling vs. Kalman, degraded copies from real video, and anything on real recordings.

---

## 8. Submission Deliverables & Organizer Questions

- Folder: `/Round2_HR_SpO2/`.
- Files: `Round2_[Condition]_[Constraint].mat` (true HDF5 **v7.3** via `h5py` in Python; **`-v7.3`** in MATLAB), `process_round2.py` (RAC-Net v3), **standalone `process_round2.m`** (classical path, zero Python), `round2/export/pathA_coeffs.mat`, `target_video.mp4`, `reference_signal.csv`, `processed_output.csv`, IEEE report (explicitly labelling `.m` as classical and stating clinical HR `MAE < 1` is not expected), validator.
- **Organizer email (copy `sp-competitions@listserv.ieee.org`):**
  1. Is a **standalone classical `process_round2.m` plus a Python pipeline (`process_round2.py`)** acceptable, as in Round 1?
  2. Confirm `/Round2_HR_SpO2/` vs. the 4-folder PDF p. 11 list.
  3. Confirm `.mat` field convention for HR + SpO₂ `reference_signal` and `processed_signal`.
  4. Confirm Round 2 portal cut-off time & timezone (16 Jan 2027).
  5. Confirm camera distance `40–60 cm` (p. 7) vs. Fig. 1 `95 cm` (p. 9) if self-collecting.

---

## 9. Updated Milestones & Cut Order (v3: 24 Dec 2026 → Deadline: 16 Jan 2027)

| Milestone | Target | Deliverables |
|---|---|---|
| **M0** | **23 Dec** | Plan committed on `round2-plan`; 4070 host handoff checklist (§10) executed; checksum manifest + aggregate-only audit; **verify whether raw videos survive for Sri Ramachandra & produce dataset × constraint testability matrix** *(edit c)*; **time Round 1 30-fold ensemble on Raspberry Pi** *(edit e)*; Regime L vs. M locked; organizer email sent |
| **M1** | **28 Dec** | **Submission v0 end-to-end:** 106-path immutability & per-device (`1e-5`) / cross-device *(edit d)* HR parity tests; **standalone `process_round2.m`** + `pathA_coeffs.mat` + parity test; **Path A v3** (`--parts ratios`) + anchor-source ablation *(edit a)*; median + pulse-rate-only control; labelled people counted per source; eval harness *(edit b: recording-level for scalar labels; oracle/within-r on UBFC-1 only)*; HDF5 v7.3 packager + validator |
| **M2** | **4 Jan** | **OOF anchors** (unit-tested); **SpO₂ v3 head** on clean recordings, 5 folds × 3 seeds; `10/20/30/60 s` curve; **31 Dec decision: if pooled skill CI includes 0 or does not beat the control, ship the ratio model and say so**; **extension + single-fold smoke test on Raspberry Pi** *(edit e)*; core ablations (§7) |
| **M3** | **9 Jan** | Tiered raw-video C1–C7 + fairness slices; **sensitivity probe**; **risk–coverage curves**; **`P-Full` / `P-Edge` / `P-Classical` profiles** (incl. cross-device parity check per *edit d*); paired per-constraint test; 3 seeds |
| **M4** | **12 Jan** | Freeze; **single locked test-set run**; CSV/LaTeX tables & figures; IEEE draft; ONNX parity check |
| **M5** | **14 Jan** | Clean-machine dry run; buffer; **submit ≤ 16 Jan 2027** |

**Cut order if behind:** (0) optional Welch HR fusion → (1) MATLAB ONNX importer / non-Pi deployment extras → (2) BP stub polish → (3) HR confidence head → (4) learned spread.  
**Never cut:** **106-path Round 1 immutability**, **per- & cross-device HR parity**, **Raspberry Pi M0 timing & M2 smoke test** *(edit e)*, OOF anchor test, baselines, Path A v3 + anchor ablation + sensitivity probe, subject-wise eval + risk–coverage, HDF5 v7.3 validator, IEEE report.

---

## 10. Handoff to the 4070 Session

Execute in exact order on the **RTX 4070 host** (implementation does NOT run on the laptop):

| Step | First Action on 4070 Host | Output / Artifact | Decision This Result Feeds |
|---:|---|---|---|
| **1** | Clone/pull repo and checkout branch `round2-plan`; verify Round 1 parent commit `e865b878cd6caa525c5cc4110892f2c57bf76220` | Synced workspace on `round2-plan` | Confirms single source of truth before coding |
| **2** | Run `python --version`, `pip freeze > env_4070.txt`, `nvidia-smi`; check `matlab` and `ffmpeg` availability | Pinned environment snapshot + GPU/tool flags | Fixes package pins; confirms CUDA training, C5 `ffmpeg` H.264 capability, and MATLAB parity runner |
| **3** | Verify the canonical **106-path Round 1 immutability hash** over `git ls-tree -r e865b878...` (including `docs/assets/*.png`; excluding only `docs/round2_recon.md`, `docs/round2_architecture.md`, `docs/official/`, and `round2/`; expected SHA-256 `df6f3888f9bedac932f289f3c0c1170314c93011e65b783302d9df2f1ab57dc0`) and verify all 31 checkpoint SHA-256 hashes | PASS / FAIL integrity gate | Hard stop/go gate before any Round 2 adapter or training run |
| **4** | Supply Google Drive dataset link directly in the 4070 session, store **only** in a git-ignored local config, download dataset **outside the repo**, and generate SHA-256 checksum manifest | Local checksum manifest + aggregate counts/bytes (no subject filenames in logs) | Verifies download integrity & data-compliance isolation |
| **5** | Run **aggregate-only** dataset audit across Sri Ramachandra `SpO2`, MCD-rPPG `saturation`, UBFC-1 (`gtdump.xmp`), UBFC-2 (HR only), `rppg_biases` (HR only): real vs. hardcoded `98.0`, sentinels (`0`/`127`), dropout, Fitzpatrick/Von Luschan + ITA bins, age `60–70+` vs. `55–59` count, SpO₂ range/variance; **check whether raw videos survive for Sri Ramachandra and build a dataset × constraint (`C1–C7`) testability matrix** *(edit c)* | Aggregate-only audit JSON + constraint-testability table (zero row-level patient metadata) | **(a)** Selects `--parts ratios` (`<` about 100 people with a measured SpO₂) vs. the full v3 head; **(b)** decides whether MCD `saturation` can be used at all; **(c)** marks powered vs. underpowered C2/C6 slices; **(d)** determines which constraints can run raw-video vs. cached-trace only and whether UBFC-1 must be downloaded |
| **6** | On the **Raspberry Pi**, time the **Round 1 30-fold ensemble** *(edit e)* plus `v5` 5-fold vs. single canonical fold (and schedule the **M2 extension + single-fold Pi smoke test**) | Latency (ms/window), peak RAM, **RTF** (plus cross-device parity vs. GPU/CPU per *edit d*) | Chooses exact **`P-Edge`** model meeting **`RTF ≤ 0.5`** and sets Pi smoke-test baseline for M2 |
| **7** | Send/check organizer email (copying `sp-competitions@listserv.ieee.org`), lock Round 1 exact 93 held-out subject IDs, and begin **M1** (incl. anchor-source ablation per *edit a*, recording-level scalar eval per *edit b*, standalone `process_round2.m`, Path A v3, HDF5 v7.3 `.mat` packager/validator) | M1 submission v0 fallback + locked splits | Unlocks M2 (OOF anchors, SpO₂ v3 head, 5-fold ensemble, Pi single-fold + extension smoke test) |
