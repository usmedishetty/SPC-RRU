# Round 2 Architecture & Execution Plan — v2 (`docs/round2_architecture.md`)

**Date:** 2026-12-21  
**Revision:** **v2 (Re-Frozen Single Source of Truth — Documentation-Only Commit on `round2-plan`)**  
**Phase:** Approved Phase 1 → **Handing off implementation to the RTX 4070 host session**  
**Execution Split:** Development, data download, training, evaluation, and benchmarking happen on the **RTX 4070 host** (where datasets live). The **laptop is for editing/planning only**.  
**System:** **RAC-Net v2** (*rPPG-Anchored Coupled Network*) extending read-only Round 1 `OmniPhysNet v5.3`  
**Round 1 Pin:** `HEAD = e865b878cd6caa525c5cc4110892f2c57bf76220` (106-path immutability SHA-256 `df6f3888f9bedac932f289f3c0c1170314c93011e65b783302d9df2f1ab57dc0`; see §1.4)  
**Official Spec:** `2027-SP-Cup-Official-Document-FaceVitals.pdf` (SHA-256 `57B4CE6C2A2BEB255757B7097106687A56561ACF38446335E2E2EE7F7815CD55`)  
**Deadline:** **16 January 2027** (26 days from 2026-12-21; confirm exact portal cut-off time and timezone)

> **Data-link handling:** The Google Drive dataset link is **intentionally NOT written into any file in this repository**. It will be supplied directly during the RTX 4070 session and stored only in a git-ignored local config outside version control.
> *(All five team edits **a–e** have been incorporated into §§1.3, 2, 4, 7, 9, and 10 below.)*

---

## 1. Mission, Profiles, Frozen Tolerances & Immutability

### 1.1 Mission
Extend read-only Round 1 (`OmniPhysNet v5.3`) into a **joint, RGB-only, real-time-capable HR + SpO₂** pipeline with one-directional physiological coupling (**HR → SpO₂**; SpO₂ never alters HR output) and a typed **BP stub** for Round 3. Round 1 tracked files at repo root remain **100% read-only** (including root `.gitignore`; Round 2 ignores belong in `round2/.gitignore`).

### 1.2 Deployment & Evaluation Profiles (Accuracy + Latency Reported for Each)
| Profile | Stack | Target Hardware | Target Speed |
|---|---|---|---|
| **`P-Full`** | Full 30-fold `v5.3` HR + 5 CV-fold SpO₂ heads + causal Kalman (`process_round2.py`) | RTX 4070 GPU | Max-accuracy reference |
| **`P-Edge`** | 5-fold `v5` generation **or** single canonical fold + 5 SpO₂ heads via ONNX Runtime *(chosen from M0 Pi timings)* | Raspberry Pi / CPU | **RTF ≤ 0.5** |
| **`P-Classical`** | Standalone **`process_round2.m`** (zero Python/NN dependency: face detection & zone traces as in Round 1, POS HR + Welch comb, Path A v2 reference-regression SpO₂ using coefficients exported from Python `round2/export/pathA_coeffs.mat`, causal Kalman, `-v7.3` `.mat` + CSV) | MATLAB (no Python) | Classical path / parity check |

*The IEEE report MUST explicitly state that `process_round2.m` is the classical path, not full RAC-Net v2.*

### 1.3 Frozen Tolerances (Fixed Before Any Test-Set Run)
Every reported figure must come from a logged run (`config`, `seed`, `git_hash`, `split_file`). Report bad results unfiltered.

| Criterion | Metric | Frozen Target / Bar | Notes |
|---|---|---|---|
| **HR Non-Regression** | MAE, RMSE, Pearson *r* on identical subject-wise test windows vs. Round 1 **per claimed slice** | MAE & RMSE ≤ **+3.0% rel**; Pearson *r* drop ≤ **0.02 abs** (and ≥ `0.97 × r_R1`) **per slice** | **Explicit caveat:** HR `MAE < 1 BPM` is **NOT** expected on clinical data (Round 1 held-out clinical baseline = `9.75 BPM`, `r=0.431`), and the IEEE report **must state this explicitly**. |
| **Parity Tolerance** *(edit d)* | Round 1 passthrough HR & normalized waveform | **`1e-5` same device & precision**; cross-device **FP32** (GPU / CPU / Pi / ONNX): **`1e-3` BPM** HR & **`1e-3`** normalized waveform (and **`1e-2` BPM** max diff if FP16/quantized, logged separately) | Verify per-device parity in M1 and cross-device/ONNX/Pi parity by M2/M4 |
| **SpO₂ Primary** | MAE (%) **and** skill CI **on every claimed constraint slice** | **MAE < 1.0%** **AND** skill 95% bootstrap CI lower bound **`> 0.0`** on **every claimed slice** | Scalar-per-recording labels evaluated **at recording level** *(edit b)*; window-level only on time-series labels (UBFC-1) |
| **SpO₂ Context** | RMSE (%), Pearson *r*, Bias, ARMS (%) | Report all; reference **ARMS ≤ 3.0%** | Quote ISO 80601-2-61 *as context only, NOT certification* |
| **SpO₂ Non-Triviality** | `skill = 1 − MAE_model / MAE_median` | 95% subject-cluster bootstrap CI lower bound **`> 0.0`** on **every claimed slice** | Compare against train-fold median & calibrated Path A v2. **Oracle-constant & within-subject *r* are used ONLY on time-series labels (UBFC-1)** — never on scalar-per-recording labels *(edit b)* |
| **Fairness (C2)** | Per-Fitzpatrick-type (I–VI) & ITA-bin MAE vs. pooled mean | Within **±25% rel** of pooled MAE (small-`n` noise floor: `±0.15%` SpO₂ / `±1.5 BPM` HR) | Report `Δ_Fitz = max_g − min_g` and `(n_subjects, n_windows)` per bin; flag `n < 5` as underpowered |
| **Sensitivity Probe** | R vs. B pulsatile AC scaling on real windows | Higher R/B → **lower** predicted SpO₂ with sensible negative slope | Otherwise explicitly flag as **mean collapse** |
| **Risk–Coverage** | MAE vs. coverage fraction sorted by SQI / `σ` | Always plotted/tabulated beside **100%-coverage unconditional metrics** | Both HR and SpO₂ |
| **Efficiency** | Params, MACs, latency, peak RAM, RTF | New params ≤ **250k** (passes 2.5× against *both* 1-fold `292,379` & 30-fold `8,771,370`) | Measured Round 1: `292,379` / fold, `8,771,370` total (`v5.3`, 30 folds) |

### 1.4 Claimed Constraints (Tiered) & Round 1 Immutability Definition

**Tiered Constraint Claims (all 7 claimed; real vs. emulated evidence MUST be labelled on every table/figure):**

| Tier | Constraints | Evaluation Depth | Evidence Label |
|---|---|---|---|
| **Full evaluation** | **C1** (low light ≤ 50 lux), **C2** (Fitzpatrick I–VI / ITA / vitiligo), **C4** (VGA/QVGA), **C5** (≤ 10 fps, ≤ 500 kbps), **C7** (≥ 40% lower-face mask) | Full raw-video degradation matrix (C2 on real stratified subjects), SpO₂ target (`MAE < 1.0%` + skill CI `> 0`), HR per-slice non-regression, risk–coverage, bootstrap CIs | `C2` = **real** (ITA-verified); `C1`, `C4`, `C5`, `C7` = **emulated** (unless real constrained captures added) |
| **Lighter evaluation** | **C3** (multi-person / motion), **C6** (aging skin **60–70+**) | Targeted evaluation: `C3` 2-face composite target-lock & contamination spot-suite + motion slice; `C6` real **`60–70+`** reported separately from `55–59` (+ supplementary `imfilter` stress) | Real `60–70+` subjects = **real** (flag small `n`!); `C3` composites & `imfilter` aging = **emulated** |

**Round 1 Immutability Test (106-path definition — locks Round 1 `docs/assets/*.png`):**  
The repo root tree SHA (`1c79b150f4a6f7166385ee94571c2c0a20848edb`) changes as soon as `docs/` or `round2/` exist. **THE canonical Round 1 immutability definition** is the SHA-256 over the `git ls-tree -r` entries for all **106** Round 1 tracked paths at commit `e865b878cd6caa525c5cc4110892f2c57bf76220` — **including Round 1's 11 `docs/assets/*.png` files**, and excluding **only** Round 2 additions (`docs/round2_recon.md`, `docs/round2_architecture.md`, `docs/official/`, and `round2/`), asserted identical against `HEAD`:
- **Canonical 106-path SHA-256:** `df6f3888f9bedac932f289f3c0c1170314c93011e65b783302d9df2f1ab57dc0`
- Plus verify SHA-256 checksums for all **30 Round 1 `.pt` checkpoints + YuNet ONNX (31 weight files)**.

---

## 2. RAC-Net v2 Architecture *(supersedes v1 §2.2 and §2.3)*

```text
RGB Video Frame(s) [H, W, 3] + real timestamps t_k
   │
   ▼
[round2/preprocessing/]
   ├──► (A) Round 1 c28_30hz [B, 28, 300] + cond_cam [B, 8] (YuNet enabled; UNMODIFIED for R1 HR)
   └──► (B) raw_rgb_zones [B, 8, 3, T_win] (ALL 8 ZONES incl. right_cheek! UN-BANDPASSED, sRGB→linear)
            + ae_awb_step_mask [B, T_win] (mask step segments; do NOT drop whole window!)
            + patch_quality_mask [B, 8, T_win] (glare/sat/occlusion/motion)
            + context {ITA_f64, lux_est, fps, res_scale, sat_frac, motion}
   │
   ▼
[round2/models/hr_adapter.py]  READ-ONLY Round 1 OmniPhysNet adapter (import src.models.omniphys)
   ├──► Full 30-fold v5.3 on 93 locked held-out recs (P-Full); v5 5-fold or 1-fold on P-Edge
   ├──► OOF anchors for any recording in Round 1 tr_pool:
   │       use ONLY Round 1 folds that did NOT train on that subject
   │       (derived deterministically from _split_within_pool; unit-tested!)
   └──► Shared semantic representation (NO hidden-feature tap by default;
           single-fold hidden tap = ablation only!):
           waveform [B, T], zone_weights [B, 7], spec_logits [B, 141], bin_logits [B, 141],
           wave_logits [B, 141], wave_entropy [B], mix_conf [B], unc [B]
           + HR Confidence Head (Stage 1)  ──► hr_conf [B] (HR bpm itself UNMODIFIED!)
           + Anchor Extractor              ──► rppg_anchor {waveform, f0_hz, harm_ratio, phase, snr_db, source}
   │
   ▼
[round2/models/spo2_path_a.py]  Path A v2: Reference-Regression RoR (SAME spec in Python & MATLAB!)
   1. Linearize sRGB → linear; slow DC_{z,c} per zone/channel (excluding ae_awb_step_mask frames).
   2. Normalize x_{z,c}(t) = C_{z,c}(t)/DC_{z,c} - 1, bandpass [0.65, 3.2 Hz] (mask-safe).
   3. Anchor `a(t)` *(edit a — M1 ablation!)*: clinical HR error is ~10 BPM so anchor `f0` can be wrong.
      Compare **(a) Round 1 OOF ensemble waveform**, **(b) leave-one-zone-out POS**, **(c) CHROM**,
      and **(d) local `f0` peak search gated by SNR**; normalize `a(t)` to unit RMS.
   4. OLS regress x_{z,c}(t) ≈ β_{z,c} · a(t) + ε on unmasked frames → slope β_{z,c}, R²_{z,c}.
   5. Per-zone RoR = slope ratio (compare R/B, R/G, G/B on val; guard near-zero/opposite sign).
   6. Combine across 8 zones (right_cheek weighted by its own SQI!) by **weighted median**.
   7. Feed 3 **pulsatile log-ratios** (R/G, R/B, G/B) to the SpO₂ head as a pulsatile signature.
   8. Robust affine fit (Huber/Theil–Sen on train fold; ± ITA/lux) → spo2_ror.
   9. sqi_spo2 = regression R² + zone agreement (inverse MAD) + (1 − sat_frac) + unmasked_frac.
   │
   ▼
[round2/models/spo2_head.py]  Semantic-Tap Neural Head (5 CV-fold heads ensembled at inference!)
   Inputs: Path A (spo2_ror, 3 log-ratios, sqi_spo2, zone R² & MAD)
           + aligned Round 1 semantic outputs (zone_weights, wave_entropy, mix_conf, unc,
             spectral peak/SNR/harmonic-ratio/f0)
           + camera context (ITA_f64, lux_est, fps, res_scale, unmasked_frac, occ_frac)
   Per CV fold k ∈ {0..4}: (spo2_prelim_k, bounded Δspo2_k, Laplace scale b_alea_k ≥ σ_min)
     + optional per-source learned offset δ_src (ONLY if MCD saturation verified real;
       inference ALWAYS uses clinical-source offset δ_clin!)
   Ensemble: μ_ens = mean_k(μ_k), σ_epist = std_k(μ_k), σ_alea = mean_k(b_k),
             σ_total = sqrt(σ_alea² + σ_epist²) (floored at σ_min)
   │
   ▼
[round2/models/consistency.py]  Causal Evidence-Accumulating Kalman (same math in Python & MATLAB!)
   1. Clip HR ∈ [42, 180] BPM, SpO₂ ∈ [70, 100]% (widen if real data exceeds).
   2. Empirical quality-gated fusion (weights per SQI bucket fitted on val; never assume RoR wins).
   3. Causal random-walk Kalman: R_t = σ_total,t², Q tuned on val, 3σ innovation gate,
      reset at video start or target switch; log MAE vs observation length (10/20/30/60 s).
   4. low_quality = 1 below SQI threshold (never fail silently).
   │
   ▼
[round2/models/bp_stub.py]  Typed abstract stub behind config flag `enable_bp: false`
```

### 2.1 Explicit Physics Caveat
RGB cameras lack an NIR (940 nm) channel; visible-band reference-regression RoR (`R/B`, `R/G`, `G/B`) is a **weak, device-, illuminant-, and melanin-dependent approximation** of Beer–Lambert arterial oxygen saturation. Treat Path A strictly as a calibrated prior, never optical ground truth.

### 2.2 OOF Anchors & Shared Semantic Representation
1. **Shared representation:** Aligned Round 1 ensemble outputs (`waveform`, `zone_weights`, `spec_logits`, `bin_logits`, `wave_logits`, `wave_entropy`, `mix_conf`, `unc`) plus per-zone raw linearized RGB traces (**all 8 zones; `right_cheek` weighted by its own SQI**). **No hidden-feature tap by default**; single-fold hidden tap (`factorized_attn` forward hook) is retained **only as an ablation**.
2. **Out-of-fold (OOF) anchors:** Round 1 (`scripts/train_clinical_omniphys.py:784-801`) partitions each cohort inside `tr_pool` deterministically via `_split_within_pool(pool_files, fold_idx, n_folds=5)` (`dom_seed = 777 + sum(ord(ch)*(i+1))`). For any recording in `tr_pool`, construct the anchor **only** from Round 1 folds that did **not** train on it (checked per generation pool: `v3.1/v5.1/v5.2` 361-rec core, `v3.3` 980, `v4` 1,280, `v5` 1,983). Held-out recordings (93 locked subjects) use all 30 folds. **Unit-test zero train-subject overlap.**
3. **Capacity sizing (regime switch after data audit):**
   - **Regime L (`N_spo2_real < 30`):** low-capacity temporal-conv / gated MLP head (~15k–45k params/head) over Path A + semantic outputs; calibrated Path A carries primary weight.
   - **Regime M (`N_spo2_real ≥ 30`):** compact semantic-tap head (up to 2-layer temporal-only Transformer / single-head cross-attn over anchor + Path A signatures, capped so 5 CV-fold heads stay `≤ 225k` params total, well under the `250k` cap).

### 2.3 Standalone MATLAB Path (`process_round2.m`)
- Ship **`process_round2.py`** (full RAC-Net v2) **AND** a **standalone `process_round2.m`** with **zero Python dependency** (mirrors Round 1): face detection and 8-zone raw un-bandpassed RGB traces as in Round 1, POS HR + Welch comb, **Path A v2 reference-regression SpO₂** loading coefficients exported from Python (`round2/export/pathA_coeffs.mat`), causal evidence-accumulating Kalman, writing **`-v7.3` `.mat`** + CSV.
- **Report MUST state that `process_round2.m` is the classical path.**
- **Same Path A spec in both languages** + parity test on shared ROI traces (`test_pathA_parity.m`, run wherever MATLAB is available).

### 2.4 Round 1 Bugs Fixed Inside `round2/` (Round 1 Untouched)
1. Raw un-bandpassed linear RGB for Path A (all 8 zones incl. `right_cheek`) — fixes `omniphys.py:638-646` zero-mean DC bug.
2. `yunet_model_path` explicitly enabled — fixes `process_round1.py:127`.
3. True HDF5 **v7.3** `.mat` via `h5py` with MATLAB 512-byte userblock — fixes `mat_exporter.py:138,197` (confirmed classic v5).
4. Actual decimated `fps` passed to GOP notch (causal option for streaming) — fixes `train_clinical_omniphys.py:126`.
5. Strict `spo2_is_real=True` filter — hard-blocks hardcoded `98.0` placeholders in UBFC-2, `rppg_biases`, and NaN defaults.
6. Float64 D65 `rgb2lab` (`ita_f64`) matching MATLAB `rgb2lab`.
7. Zero biometric leak into HR or SpO₂ inputs.

---

## 3. Interface Contract (`round2/models/interface.py`)

Frozen dataclass `RACNetOutput`:
- `hr_bpm: float32 [B]` (`[42, 180]`), `hr_conf: float32 [B]` (`[0, 1]`, Stage 1 calibrated)
- `rppg_anchor: dict` (`waveform [B, T]`, `f0_hz [B]`, `harm_ratio [B]`, `phase [B, T]`, `snr_db [B]`, `source [B]` enum `{0=oof_omni, 1=lozo_pos, 2=chrom, 3=zero}`)
- `spo2_ror: float32 [B]` (`[70, 100]`), `spo2_log_ratios: float32 [B, 3]` (`[log_rg, log_rb, log_gb]`)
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

## 6. Three-Stage Training & MIL Losses

- **M1 Baselines (Submission v0):** Round 1 HR passthrough; train-fold median SpO₂; Path A v2 reference-regression RoR (R/B vs R/G vs G/B) with **anchor-source ablation** *(edit a: Round 1 ensemble / LOZO POS / CHROM / SNR-gated local `f0` peak search — required because clinical HR error is ~10 BPM so anchor `f0` can be wrong)*; **MIL baseline**.
- **Stage 1 — HR confidence:** Freeze Round 1; train calibrator on **OOF / unseen windows** + C1/C4/C5/C7/motion degradations against rank-normalized `|HR_err|`. Verify reliability curve + Spearman `ρ`.
- **Stage 2 — SpO₂ heads (5 CV folds):** Freeze Round 1 (OOF anchors for `tr_pool`). Fit Path A v2 via robust least squares (Huber/Theil–Sen) per train fold. Train semantic-tap SpO₂ head with:
  - **MIL for scalar-per-recording labels:** precision-weighted aggregate `μ_rec = Σ w_i μ_i / Σ w_i`, L1 loss on `|μ_rec − y_rec|`, within-recording stability penalty `λ_stab · mean_i |μ_i − sg(μ_rec)|`.
  - **Per-window L1 ONLY on time-series labels** (e.g., UBFC-1 `gtdump.xmp`).
  - **Laplace NLL** (`b ≥ σ_min`) + annealed SQI-weighted **Huber RoR prior** penalty (fairness-audited across Fitzpatrick/lux bins).
  - **Per-source learned offset `δ_src`:** enabled **ONLY** if MCD `saturation` is verified real; inference always uses the **clinical-source offset `δ_clin`**.
  - Anchor aug (phase jitter, amp scale, dropout to POS/CHROM/zero), C1–C7 + fps aug, balanced sampling, EMA `0.995`, early stop on subject-wise val MAE.
- **Stage 3 — Joint FT (optional, HR guard):** Unfreeze ≤ last 1–2 HR layers at `1/10–1/20 ×` LR; discard HR weights if any slice breaches §1.3 HR non-regression tolerances. Report guard outcome; **3 seeds** mean ± SD on final config.

---

## 7. Evaluation Protocol, Ablations & Optional Items

- **Metrics:** HR (BPM) & SpO₂ (%): MAE, RMSE, Pearson *r*, bias, repeated-measures Bland–Altman, uncertainty coverage, **ARMS**, **skill vs. train-fold median** (95% subject-cluster bootstrap CI, `n_boot ≥ 2000`). **Scalar-per-recording SpO₂ labels are evaluated at recording level; oracle per-subject constant & within-subject *r* are used ONLY on time-series labels (UBFC-1)** *(edit b)*.
- **Mandatory v2 diagnostics:**
  1. **Risk–coverage curves** (MAE vs. coverage by SQI / `σ_total`) for **HR and SpO₂**, always beside unconditional (100%) metrics.
  2. **Sensitivity probe** (scale R vs. B pulsatile AC amplitude in real windows; require negative slope, else flag mean collapse).
  3. **MAE vs. observation length** (`10 / 20 / 30 / 60 s`) under causal evidence-accumulating Kalman.
  4. **Profiles table:** `P-Full`, `P-Edge`, `P-Classical` (accuracy + latency + RTF + params + MACs).
- **Ablations:** Median · Path A v2 only (R/B, R/G, G/B) · Anchor source (OOF ensemble wave, LOZO POS, CHROM, none) · Semantic-tap w/o vs w/ Path A · w/o vs w/ 3 log-ratios · w/o vs w/ AE/AWB mask · **Single-fold hidden-feature tap (ablation only)** · MIL vs naive per-window · 1-head vs 5-fold CV ensemble · Consistency pieces alone · Per-source offset (if MCD real) · Stage 3 off/on.
- **Optional (cut first):** HR fusion with classical Welch HR under HR guard; conformal intervals.

---

## 8. Submission Deliverables & Organizer Questions

- Folder: `/Round2_HR_SpO2/`.
- Files: `Round2_[Condition]_[Constraint].mat` (true HDF5 **v7.3** via `h5py` in Python; **`-v7.3`** in MATLAB), `process_round2.py` (RAC-Net v2), **standalone `process_round2.m`** (classical path, zero Python), `round2/export/pathA_coeffs.mat`, `target_video.mp4`, `reference_signal.csv`, `processed_output.csv`, IEEE report (explicitly labelling `.m` as classical and stating clinical HR `MAE < 1` is not expected), validator.
- **Organizer email (copy `sp-competitions@listserv.ieee.org`):**
  1. Is a **standalone classical `process_round2.m` plus a Python pipeline (`process_round2.py`)** acceptable, as in Round 1?
  2. Confirm `/Round2_HR_SpO2/` vs. the 4-folder PDF p. 11 list.
  3. Confirm `.mat` field convention for HR + SpO₂ `reference_signal` and `processed_signal`.
  4. Confirm Round 2 portal cut-off time & timezone (16 Jan 2027).
  5. Confirm camera distance `40–60 cm` (p. 7) vs. Fig. 1 `95 cm` (p. 9) if self-collecting.

---

## 9. Updated Milestones & Cut Order (Today: 21 Dec 2026 → Deadline: 16 Jan 2027)

| Milestone | Target | Deliverables |
|---|---|---|
| **M0** | **23 Dec** | Plan committed on `round2-plan`; 4070 host handoff checklist (§10) executed; checksum manifest + aggregate-only audit; **verify whether raw videos survive for Sri Ramachandra & produce dataset × constraint testability matrix** *(edit c)*; **time Round 1 30-fold ensemble on Raspberry Pi** *(edit e)*; Regime L vs. M locked; organizer email sent |
| **M1** | **28 Dec** | **Submission v0 end-to-end:** 106-path immutability & per-device (`1e-5`) / cross-device *(edit d)* HR parity tests; **standalone `process_round2.m`** + `pathA_coeffs.mat` + parity test; **Path A v2** (ref-regression RoR, AE/AWB mask, 3 log-ratios) + **anchor-source ablation** *(edit a: Round 1 ensemble / LOZO POS / CHROM / SNR-gated local `f0` peak search)*; **MIL baseline** + median; eval harness *(edit b: recording-level for scalar labels; oracle/within-r on UBFC-1 only)*; HDF5 v7.3 packager + validator |
| **M2** | **4 Jan** | **OOF anchors** (unit-tested); **semantic-tap SpO₂ head** (+ Stage 1 HR conf); **5 CV-fold head ensemble** (epistemic + Laplace `σ`); **evidence-accumulating causal Kalman** + `10/20/30/60 s` curve; **extension + single-fold smoke test on Raspberry Pi** *(edit e)*; core ablations (incl. single-fold hidden tap) |
| **M3** | **9 Jan** | Tiered raw-video C1–C7 + fairness slices; **sensitivity probe**; **risk–coverage curves**; **`P-Full` / `P-Edge` / `P-Classical` profiles** (incl. cross-device parity check per *edit d*); Stage 3 + HR guard; 3 seeds |
| **M4** | **12 Jan** | Freeze; **single locked test-set run**; CSV/LaTeX tables & figures; IEEE draft; ONNX parity check |
| **M5** | **14 Jan** | Clean-machine dry run; buffer; **submit ≤ 16 Jan 2027** |

**Cut order if behind:** (0) optional Welch HR fusion & conformal intervals → (1) MATLAB ONNX importer / non-Pi deployment extras → (2) BP stub polish → (3) Stage 3 → (4) Transformer → 1-D conv → (5) learned `σ` → bucketed `σ`.  
**Never cut:** **106-path Round 1 immutability**, **per- & cross-device HR parity**, **Raspberry Pi M0 timing & M2 smoke test** *(edit e)*, OOF anchor test, baselines, Path A v2 + anchor ablation + sensitivity probe, subject-wise eval + risk–coverage, HDF5 v7.3 validator, IEEE report.

---

## 10. Handoff to the 4070 Session

Execute in exact order on the **RTX 4070 host** (implementation does NOT run on the laptop):

| Step | First Action on 4070 Host | Output / Artifact | Decision This Result Feeds |
|---:|---|---|---|
| **1** | Clone/pull repo and checkout branch `round2-plan`; verify Round 1 parent commit `e865b878cd6caa525c5cc4110892f2c57bf76220` | Synced workspace on `round2-plan` | Confirms single source of truth before coding |
| **2** | Run `python --version`, `pip freeze > env_4070.txt`, `nvidia-smi`; check `matlab` and `ffmpeg` availability | Pinned environment snapshot + GPU/tool flags | Fixes package pins; confirms CUDA training, C5 `ffmpeg` H.264 capability, and MATLAB parity runner |
| **3** | Verify the canonical **106-path Round 1 immutability hash** over `git ls-tree -r e865b878...` (including `docs/assets/*.png`; excluding only `docs/round2_recon.md`, `docs/round2_architecture.md`, `docs/official/`, and `round2/`; expected SHA-256 `df6f3888f9bedac932f289f3c0c1170314c93011e65b783302d9df2f1ab57dc0`) and verify all 31 checkpoint SHA-256 hashes | PASS / FAIL integrity gate | Hard stop/go gate before any Round 2 adapter or training run |
| **4** | Supply Google Drive dataset link directly in the 4070 session, store **only** in a git-ignored local config, download dataset **outside the repo**, and generate SHA-256 checksum manifest | Local checksum manifest + aggregate counts/bytes (no subject filenames in logs) | Verifies download integrity & data-compliance isolation |
| **5** | Run **aggregate-only** dataset audit across Sri Ramachandra `SpO2`, MCD-rPPG `saturation`, UBFC-1 (`gtdump.xmp`), UBFC-2 (HR only), `rppg_biases` (HR only): real vs. hardcoded `98.0`, sentinels (`0`/`127`), dropout, Fitzpatrick/Von Luschan + ITA bins, age `60–70+` vs. `55–59` count, SpO₂ range/variance; **check whether raw videos survive for Sri Ramachandra and build a dataset × constraint (`C1–C7`) testability matrix** *(edit c)* | Aggregate-only audit JSON + constraint-testability table (zero row-level patient metadata) | **(a)** Selects **Regime L** (`< 30` real SpO₂ subjects) vs. **Regime M** (`≥ 30`); **(b)** enables/disables **per-source offset `δ_src`** (only if MCD `saturation` verified real); **(c)** marks powered vs. underpowered C2/C6 slices; **(d)** determines which constraints can run raw-video vs. cached-trace only and whether UBFC-1 must be downloaded |
| **6** | On the **Raspberry Pi**, time the **Round 1 30-fold ensemble** *(edit e)* plus `v5` 5-fold vs. single canonical fold (and schedule the **M2 extension + single-fold Pi smoke test**) | Latency (ms/window), peak RAM, **RTF** (plus cross-device parity vs. GPU/CPU per *edit d*) | Chooses exact **`P-Edge`** model meeting **`RTF ≤ 0.5`** and sets Pi smoke-test baseline for M2 |
| **7** | Send/check organizer email (copying `sp-competitions@listserv.ieee.org`), lock Round 1 exact 93 held-out subject IDs, and begin **M1** (incl. anchor-source ablation per *edit a*, recording-level scalar eval per *edit b*, standalone `process_round2.m`, Path A v2, MIL baseline, HDF5 v7.3 `.mat` packager/validator) | M1 submission v0 fallback + locked splits | Unlocks M2 (OOF anchors, semantic-tap head, 5-CV-fold ensemble, evidence accumulation, Pi single-fold + extension smoke test) |
