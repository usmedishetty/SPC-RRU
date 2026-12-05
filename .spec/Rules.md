# Engineering Rules
## FaceVitals (`OmniPhysNet v5.3`) — Project Standards

---

## 1. Signal Processing & ML Integrity

1. **No Static Skin-Color Thresholds:** Static RGB, HSV, or YCrCb pixel filters are prohibited. Use geometric facial ROIs and CIE $L^*a^*b^*$ subject-relative ITA/chromatic divergence (`src/preprocessing/ita.py`, `occlusion.py`).
2. **No Biometric Label Leakage:** Demographic/ground-truth vitals (`age, SBP, DBP, SpO2`) must stay masked (`cam_cond_mask`) during HR inference in `OmniPhysNet`.
3. **Photometric Linearity:** Retinex low-light enhancement (`src/preprocessing/retinex.py`) must act on linearized luminance with uniform RGB scalar gain so inter-channel R:G:B ratios remain undistorted.
4. **Subject-Disjoint Splits:** Training, internal cross-validation folds, and held-out test partitions split by base subject ID (`_split_groups_by_subject` and `_split_within_pool` in `scripts/train_clinical_omniphys.py`).
5. **Physical Variance Floor:** Predicted uncertainties must be lower-bounded by the instantaneous Cramér-Rao Lower Bound (`src/evaluation/crlb.py`).
6. **Zero Fabricated Vitals on Loss of Lock:** Missing face tracking or empty skin ROIs must trigger `ABSTAIN` (`NaN`) inside `ConfidenceGatedRouter`.

---

## 2. MATLAB Parity & Packaging Rules

1. **Dual Entrypoints:** Maintain functional Round 1 entrypoints in both Python (`process_round1.py`) and MATLAB (`process_round1.m`).
2. **Verified `.mat` Schema:** All exported `.mat` containers must include `facial_video`, `roi_data`, `reference_signal`, `processed_signal`, `metrics`, and `params`, verified via `SubmissionMATExporter.validate_mat`.

---

## 3. Dataset Privacy & Compliance

1. **Restricted UBFC Subjects:** Never include UBFC `subject21` or `subject27` in exported artifacts, demo videos, or visualizations.
2. **Clinical Governance:** Use Sri Ramachandra Hospital clinical data (`IEC/23/FEB/177/08`) solely under the IEEE SP Cup organizer agreement.
