# Application Flow & Runtime Lifecycle
## FaceVitals (`OmniPhysNet v5.3`) — Inference, Routing & Export Flow

---

## 1. Execution Flow (`src/submission/process_round1.py`)

```mermaid
stateDiagram-v2
    [*] --> LOAD_MODELS : Load 30-fold v5.3 ensemble
    LOAD_MODELS --> TRACK_ROIS : Read frame stream
    TRACK_ROIS --> CONDITIONING : LC-MSR (C1), ITA (C2), Mask Gate (C7)
    CONDITIONING --> FEATURE_TENSOR : Resample to 30 Hz, bandpass [0.65, 3.2 Hz], 28-ch tensor
    FEATURE_TENSOR --> ENSEMBLE_INFER : 30-fold inverse-variance + entropy decoding
    FEATURE_TENSOR --> CLASSICAL_POS : POS + GOP notch filter + Lomb-Scargle/Welch comb
    ENSEMBLE_INFER --> ROUTER : Compute CRLB variance floor and SQI
    CLASSICAL_POS --> ROUTER
    ROUTER --> VITERBI : Clamp |dHR/dt| <= 8 BPM/s
    VITERBI --> EXPORT : Write .mat (v7.3), CSVs, MP4 & validate schema
    EXPORT --> [*]
```

---

## 2. Confidence-Gated Router (`src/classical/harmonic_estimator.py`)

| Mode | Trigger Condition | Behavior |
| :--- | :--- | :--- |
| **`DEEP`** | `sqi >= tau_high` and `track_confidence >= min_track_conf` | Uses neural ensemble HR prediction with CRLB-floored variance |
| **`BLEND`** | `tau_low <= sqi < tau_high` | Precision-weighted inverse-variance fusion of neural and classical HR |
| **`FALLBACK`** | `sqi < tau_low` with valid skin ROI | Switches to `HarmonicCombEstimator` classical estimate |
| **`ABSTAIN`** | `track_confidence <= 0` or `valid_roi_fraction <= 0` | Emits `NaN` with explicit fault code `ERR_TARGET_OR_SKIN_LOST` |

---

## 3. Target-Locked Tracking (`src/preprocessing/face_tracker.py`)

1. Enrolls primary subject on first valid face detection using upper-face appearance features (`[0.10h..0.52h]`, invariant to lower-face surgical masks).
2. Associates subsequent detections via cosine similarity + 6-state Kalman kinematic distance, rejecting bystanders.
3. Coasts up to `max_coast_frames` during brief occlusions before flagging tracking loss.
