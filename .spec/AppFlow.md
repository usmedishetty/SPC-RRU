# Application Flow & Runtime State Machine (AppFlow)
## FaceVitals-SPC v2.0 — Offline Evaluation, Real-Time Edge Streaming & Fallback Lifecycle

**Project Slug:** `facevitals-spc-v2`  
**Memory URI:** `viking://projects/facevitals-spc-v2/spec/appflow`  

---

## 1. Dual Operating Modes

FaceVitals-SPC v2.0 supports two unified execution paths sharing the exact same Stage 1–3 computational graph (guaranteeing zero train–inference or offline–online skew):

1. **Offline Recorded Evaluation Mode (Rounds 1–3 Batch & Ablation Harness):**
   - Reads recorded video (`target_video.mp4` / UBFC / PURE / Organizer clinical recordings) and ground-truth reference telemetry (`reference_signal.csv` or `gtdump.xmp`).
   - Executes deterministic frame-by-frame causal streaming over the full recording (zero future frame peeking) to mirror real-time deployment.
   - Computes metrics (MAE, RMSE, Pearson $r$, Bland–Altman LoA, CRLB 95% coverage, Fitzpatrick stratum breakdown) and writes validated `.mat` + `.csv` + annotated `.mp4` submission bundles.
2. **Online Real-Time Edge Streaming Mode (Round 3 Raspberry Pi 5 Live Demo):**
   - Captures live RGB frames at $10\text{–}30\text{ fps}$ via V4L2 / Raspberry Pi Camera Blockset with monotonic hardware timestamps.
   - Maintains lock-free circular ring buffers for causal TCN taps, $O(1)$ diagonal SSM hidden states, and rolling $10\text{ s}$ spectral buffers for classical fallback verification.
   - Emits real-time vital telemetry, BVP trace, ROI attention overlays, CRLB confidence bands, and router mode at $1\text{ Hz}$ display cadence ($30\text{ Hz}$ internal state update).

---

## 2. Runtime Execution State Machine

```mermaid
stateDiagram-v2
    [*] --> BOOT_VERIFY : Start Session
    BOOT_VERIFY --> TARGET_ACQUIRE : Checksums & Calibration Loaded
    BOOT_VERIFY --> FAULT_HALT : Missing Weights / Invalid Config

    TARGET_ACQUIRE --> WARMUP_BUFFER : Primary Face Enrolled (z_ref Locked)
    TARGET_ACQUIRE --> TARGET_ACQUIRE : Waiting for Valid Subject

    WARMUP_BUFFER --> ROUTER_EVAL : >= 5.0s Valid Frames Accumulated
    WARMUP_BUFFER --> TRACK_COAST : Target Temporarily Lost

    state ROUTER_EVAL {
        [*] --> MODE_DEEP : SQI >= tau_high & c_trk >= 0.7
        [*] --> MODE_BLEND : tau_low <= SQI < tau_high
        [*] --> MODE_FALLBACK : SQI < tau_low & Valid Skin > 0
        [*] --> MODE_ABSTAIN : Zero Visible Skin / Severe Artifact
    }

    ROUTER_EVAL --> ROUTER_EVAL : Next Frame (O(1) Step <= 20ms)
    ROUTER_EVAL --> TRACK_COAST : Target Occluded / Out of Frame

    TRACK_COAST --> ROUTER_EVAL : Target Re-Identified (Cosine >= tau_id)
    TRACK_COAST --> MODE_ABSTAIN_HOLD : Coast Timeout (> 1.5s)

    MODE_ABSTAIN_HOLD --> TARGET_ACQUIRE : Re-Lock Requested / Subject Returns

    ROUTER_EVAL --> EXPORT_VALIDATE : End of Stream / Recording Complete
    EXPORT_VALIDATE --> [*] : Schema Verified (.mat, .csv, .mp4)
```

---

## 3. Target-Locking & Bystander Rejection Journey (Constraint C3)

1. **Enrollment (`TARGET_ACQUIRE`):**
   - On initialization, the system locks onto the operator-selected bounding box (or the highest-centrality frontal face during automated offline evaluation).
   - Extracts the 128-D upper-face Re-ID embedding $\mathbf{z}_{\text{ref}}$ strictly from the supraorbital/periocular crop (mask-invariant for C7) and initializes the 7-state Kalman filter $[c_x, c_y, s, r, \dot{c}_x, \dot{c}_y, \dot{s}]^\top$.
2. **Continuous Association (Every 6th Frame Detection + Every-Frame KLT):**
   - Computes joint Mahalanobis kinematic cost + Re-ID cosine distance for all candidate detections.
   - Any candidate violating either the kinematic gate ($d_M^2 \ge \chi^2_{0.95}$) or the appearance gate ($\cos(\mathbf{z}_j, \mathbf{z}_{\text{ref}}) < \tau_{\text{id}}$) is classified as a **Bystander** and discarded before Stage 1 preprocessing.
3. **Graceful Occlusion Coasting (`TRACK_COAST`):**
   - If the locked target briefly turns away or is crossed by a bystander, the tracker coasts on Kalman motion for up to $1.5\text{ s}$ while tagging `valid_mask = 0` so corrupted frames never enter the physiological buffer.
   - If occlusion persists beyond $1.5\text{ s}$, the system transitions to `MODE_ABSTAIN_HOLD`, emits `NaN` with diagnostic fault code `ERR_TARGET_LOST`, and waits for Re-ID recovery of the original subject.

---

## 4. CRLB Confidence-Gated Routing & Zero-Silent-Failure Policy

Every inference step evaluates the instantaneous Signal Quality Index ($\text{SQI}_t$) derived from the neural-to-CRLB variance ratio ($\hat{\sigma}^2_{\text{deep}} / \text{CRLB}$), spectral peak-to-noise ratio, and ROI validity coverage:

| Router Mode | Trigger Condition | Vital Output Behavior | UI & Log Telemetry Status |
| :--- | :--- | :--- | :--- |
| **`DEEP`** | $\text{SQI}_t \ge \tau_{\text{high}}$ and $c_{\text{trk}} \ge 0.7$ | Direct Student outputs ($\widehat{\text{HR}}, \widehat{\text{SpO}}_2, \widehat{\text{SBP}}, \widehat{\text{DBP}}$) + CRLB-floored 95% CI. | Emerald badge (`NOMINAL`) |
| **`BLEND`** | $\tau_{\text{low}} \le \text{SQI}_t < \tau_{\text{high}}$ | Inverse-variance fusion of Student HR and Classical Harmonic Estimator HR; SpO₂/BP widen CI proportionally. | Amber badge (`DEGRADED — FUSED`) |
| **`FALLBACK`** | $\text{SQI}_t < \tau_{\text{low}}$ with valid skin ROI | Deterministic Classical POS/CHROM + Harmonic Comb HR output; SpO₂/BP flagged as low-confidence or held with wide CI. | Orange badge (`CLASSICAL FALLBACK`) |
| **`ABSTAIN`** | $c_{\text{trk}} = 0$, zero valid upper-face skin, or sensor saturation | Outputs explicit `NaN` across all vitals + structured fault code (`ERR_LOW_SKIN`, `ERR_OCCLUDED`, `ERR_TARGET_LOST`). Never fabricates default values. | Crimson badge (`ABSTAIN`) |

---

## 5. Automated Submission Export & Verification Flow

1. **Stream Completion Trigger:** Flushes async ring buffers and finalizes full-video temporal alignment against ground-truth reference timestamps (if available).
2. **Metric Computation:** Computes MAE, RMSE, Pearson $r$, Bland–Altman bias/LoA, Fitzpatrick stratum metrics, and p50/p95 latency statistics.
3. **Artifact Serialization:** Writes `Round{X}_{Condition}_{Constraint}.mat` (HDF5 v7.3), `Subject{ID}_{SkinTone}_{Condition}_{Parameter}.csv`, `processed_output.csv`, `reference_signal.csv`, annotated `target_video.mp4`, and (in Round 3) `benchmark_comparison.csv`.
4. **Post-Write Schema Audit:** Reloads the generated `.mat` and `.csv` artifacts in read-only mode to verify exact subject-ID consistency, array shapes, absence of unintended `Inf` values, and directory structure compliance before returning exit status `0`.

