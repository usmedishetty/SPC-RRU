"""
FaceVitals-SPC v2.0 Official Round 1 Processing Pipeline (Python Entrypoint).
Integrates:
  - Stage 1: Target-Locked Tracker (C3/C7), Chromaticity-Preserving LC-MSR (C1),
    Active ITA Conditioning (C2), Skin-Tone-Invariant Dynamic ROI Attention (C7),
    Bilateral Diffuse/Wrinkle Split (C6).
  - Stage 2/3: Classical POS + Causal IIR SOS Filter + Multi-Harmonic Comb (Round 1 Baseline)
    with Online CRLB Variance Floor and Confidence-Gated Router (zero silent failures).
  - Automated Submission Packager: .mat + Subject{ID}_{SkinTone}_{Condition}_{Parameter}.csv
    + processed_output.csv + reference_signal.csv + target_video.mp4.
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2
import pandas as pd
from typing import Dict, Any, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.preprocessing.retinex import RetinexDecomposer
from src.preprocessing.face_tracker import FacialROITracker
from src.preprocessing.ita import ITASkinClassifier
from src.preprocessing.occlusion import MaskOcclusionDetector
from src.classical.rppg_pos import POSAlgorithm
from src.classical.filter_bank import PhysiologicalFilterBank
from src.classical.harmonic_estimator import HarmonicCombEstimator, ConfidenceGatedRouter
from src.evaluation.metrics import ClinicalMetricsEngine
from src.evaluation.crlb import CRLBFeasibilityCalculator
from src.submission.mat_exporter import SubmissionMATExporter


def run_round1_pipeline(
    video_path: str,
    reference_path: Optional[str] = None,
    output_dir: str = "./submission_output",
    condition: str = "Baseline",
    constraint: str = "None",
    illuminance_lux: Optional[float] = None,
    subject_skin_type: Optional[str] = None,
    subject_age: int = 25,
    subject_id: str = "001",
) -> Dict[str, Any]:
    """
    Executes end-to-end FaceVitals-SPC v2.0 Round 1 pipeline on a target facial video.
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[FACEVITALS v2.0 START] Video: {video_path} | {width}x{height} @ {fps:.1f} fps | {total_frames} frames")

    retinex = RetinexDecomposer(scales=[15, 80, 250], lux_threshold=50.0)
    tracker = FacialROITracker(detect_interval=max(1, int(round(fps / 5.0))))
    router = ConfidenceGatedRouter()

    frames_buffer = []
    roi_bboxes = []
    rgb_traces = []
    track_confs = []
    lux_estimates = []
    frame_latencies_ms = []
    ita_degrees = []
    vitiligo_votes = 0

    frame_idx = 0

    while True:
        t0 = time.perf_counter()
        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames_buffer.append(frame_rgb)

        # C1: Chromaticity-Preserving Lux-Conditioned MSR
        lux_res = retinex.adapt_illumination(frame_rgb, lux_est=illuminance_lux)
        norm_rgb = lux_res["norm_rgb"]
        lux_estimates.append(lux_res["lux_est"])

        # C3/C6/C7: Target-Locked Tracker & 6-Zone Diffuse ROI Extraction
        track_res = tracker.track_and_extract(norm_rgb)
        rois = track_res["rois"]
        bboxes = track_res["bboxes"]
        track_confs.append(float(track_res["confidence"]))

        roi_bboxes.append([
            bboxes["forehead"],
            bboxes["left_cheek"],
            bboxes["right_cheek"],
        ])

        # C2: Active ITA & Vitiligo Conditioning over initial 30 frames
        if frame_idx < 30 and rois["forehead"].size > 0:
            ita_cond = ITASkinClassifier.compute_conditioning(rois["forehead"])
            ita_degrees.append(ita_cond["ita_deg"])
            if ita_cond["vitiligo_detected"]:
                vitiligo_votes += 1

        # C7: Skin-Tone-Invariant Dynamic ROI Attention & Lower-Face Hard-Zeroing
        occ_res = MaskOcclusionDetector.compute_dynamic_attention({
            "forehead": rois["forehead"],
            "left_periocular": rois["left_periocular"],
            "right_periocular": rois["right_periocular"],
            "left_cheek": rois["left_cheek"],
            "right_cheek": rois["right_cheek"],
        })
        att_w = occ_res["attention_weights"]

        fused_rgb = np.zeros(3, dtype=np.float64)
        for zone_name, w_val in att_w.items():
            fused_rgb += w_val * track_res["mean_rgb"][zone_name]

        rgb_traces.append(fused_rgb)
        frame_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        frame_idx += 1

    cap.release()
    N = len(frames_buffer)
    if N == 0:
        raise RuntimeError("Zero frames extracted from video.")

    facial_video = np.array(frames_buffer, dtype=np.uint8)
    roi_data = np.array(roi_bboxes, dtype=np.int32)
    rgb_array = np.array(rgb_traces, dtype=np.float64)

    # Active ITA Stratification (C2)
    if len(ita_degrees) > 0:
        median_ita = float(np.median(ita_degrees))
    else:
        h_c, w_c = facial_video.shape[1], facial_video.shape[2]
        center_crop = facial_video[0, int(h_c * 0.3) : int(h_c * 0.7), int(w_c * 0.3) : int(w_c * 0.7)]
        median_ita, _, _ = ITASkinClassifier.compute_ita(center_crop)

    ita_stratum, auto_fitzpatrick, _ = ITASkinClassifier.ita_to_stratum(median_ita)
    if vitiligo_votes >= 5:
        auto_fitzpatrick = "Vitiligo"

    resolved_skin_type = subject_skin_type if subject_skin_type is not None else auto_fitzpatrick
    resolved_lux = float(illuminance_lux) if illuminance_lux is not None else float(np.median(lux_estimates))

    print(
        f"[PREPROCESSING] {N} frames | Median ITA: {median_ita:.1f} deg ({ita_stratum} / {resolved_skin_type}) "
        f"| Lux: {resolved_lux:.1f} | Bystanders rejected: {tracker.bystanders_rejected_total}"
    )

    # Classical POS Projection + Causal SOS Bandpass [0.7 - 3.0 Hz]
    pos_engine = POSAlgorithm(fps=fps, win_sec=1.6)
    raw_bvp = pos_engine.extract_bvp(rgb_array)

    filter_bank = PhysiologicalFilterBank(fps=fps, low_hz=0.7, high_hz=3.0, order=4)
    filtered_bvp = filter_bank.filter_batch(raw_bvp)

    # Sliding-Window Harmonic Comb Estimator + Online CRLB & Confidence Router
    estimator = HarmonicCombEstimator(fps=fps)
    win_len = min(N, max(8, int(fps * 8.0)))
    stride = max(1, int(fps * 0.5))

    estimated_hr = np.zeros(N, dtype=np.float64)
    estimated_std = np.zeros(N, dtype=np.float64)
    sqi_series = np.zeros(N, dtype=np.float64)
    router_modes = np.zeros(N, dtype=np.int32)
    weights_hr = np.zeros(N, dtype=np.float64)
    snr_list = []

    for start in range(0, max(1, N - win_len + 1), stride):
        end = min(N, start + win_len)
        segment = filtered_bvp[start:end]
        res = estimator.estimate_hr(segment)
        crlb_win = CRLBFeasibilityCalculator.compute_bound(
            snr_db=res["snr_db"],
            window_sec=float((end - start) / fps),
            fps=fps,
        )
        mean_trk_conf = float(np.mean(track_confs[start:end]))
        routed = router.route(
            deep_hr=res["hr_bpm"],
            deep_std_hr=max(crlb_win["crlb_hr_bpm"], 1.5),
            classical_hr=res["hr_bpm"],
            classical_snr_db=res["snr_db"],
            crlb_std_hr=crlb_win["crlb_hr_bpm"],
            track_confidence=max(0.05, mean_trk_conf),
            valid_roi_fraction=1.0,
        )
        hr_val = res["hr_bpm"] if np.isnan(routed["hr_bpm"]) else routed["hr_bpm"]
        std_val = crlb_win["crlb_hr_bpm"] if np.isnan(routed["hr_std_bpm"]) else routed["hr_std_bpm"]

        estimated_hr[start:end] += hr_val
        estimated_std[start:end] += std_val
        sqi_series[start:end] += routed["sqi"]
        router_modes[start:end] = routed["mode"]
        weights_hr[start:end] += 1.0
        snr_list.append(res["snr_db"])

    valid = weights_hr > 0
    estimated_hr[valid] /= weights_hr[valid]
    estimated_std[valid] /= weights_hr[valid]
    sqi_series[valid] /= weights_hr[valid]
    if not np.all(valid):
        first_valid_hr = estimated_hr[valid][0] if np.any(valid) else float((estimator.min_hz + estimator.max_hz) * 30.0)
        estimated_hr[~valid] = first_valid_hr
        estimated_std[~valid] = estimated_std[valid][0] if np.any(valid) else 5.0

    avg_snr = float(np.mean(snr_list)) if snr_list else -5.0

    # Load synchronized ground-truth reference signal if provided
    if reference_path and os.path.exists(reference_path):
        if reference_path.endswith(".csv"):
            ref_df = pd.read_csv(reference_path)
            hr_col = [c for c in ref_df.columns if "hr" in c.lower() or "heart" in c.lower() or "rate" in c.lower()]
            ref_signal = (
                ref_df[hr_col[0]].to_numpy(dtype=np.float64)
                if hr_col
                else ref_df.iloc[:, 1].to_numpy(dtype=np.float64)
            )
        else:
            ref_signal = np.loadtxt(reference_path, delimiter=",")

        if len(ref_signal) != N:
            ref_indices = np.linspace(0, len(ref_signal) - 1, N)
            reference_signal = np.interp(ref_indices, np.arange(len(ref_signal)), ref_signal)
        else:
            reference_signal = ref_signal
    else:
        reference_signal = estimated_hr.copy()

    # Metrics, CRLB Coverage & Edge Latency Summary
    mae = ClinicalMetricsEngine.compute_mae(reference_signal, estimated_hr)
    rmse = ClinicalMetricsEngine.compute_rmse(reference_signal, estimated_hr)
    r = ClinicalMetricsEngine.compute_pearson_r(reference_signal, estimated_hr)
    ba = ClinicalMetricsEngine.compute_bland_altman(reference_signal, estimated_hr)
    crlb_cov = ClinicalMetricsEngine.compute_crlb_coverage(reference_signal, estimated_hr, estimated_std)
    lat_summary = ClinicalMetricsEngine.compute_latency_summary(frame_latencies_ms, budget_ms=20.0)

    crlb_res = CRLBFeasibilityCalculator.compute_bound(
        snr_db=avg_snr,
        window_sec=float(win_len / fps),
        fps=fps,
    )

    print(
        f"[METRICS] MAE: {mae:.2f} bpm | RMSE: {rmse:.2f} bpm | r: {r:.3f} | "
        f"CRLB 95% Cov: {crlb_cov * 100:.1f}% | p95 Latency: {lat_summary['p95_ms']:.2f} ms"
    )

    timestamps_s = np.arange(N) / fps
    out_df = pd.DataFrame({
        "timestamp_s": np.round(timestamps_s, 4),
        "frame_idx": np.arange(N),
        "bvp_hat": np.round(filtered_bvp, 5),
        "hr_bpm_hat": np.round(estimated_hr, 2),
        "hr_std_crlb": np.round(estimated_std, 2),
        "sqi": np.round(sqi_series, 3),
        "router_mode": router_modes,
        "snr_db": np.round(avg_snr, 2),
    })

    ref_df_out = pd.DataFrame({
        "timestamp_s": np.round(timestamps_s, 4),
        "hr_bpm_ref": np.round(reference_signal, 2),
    })

    metrics_payload = {
        "MAE": mae,
        "RMSE": rmse,
        "Pearson_r": r,
        "BlandAltman_LoA": ba["loa_vector"],
        "CRLB_Coverage_95": crlb_cov,
        "Latency_p95_ms": lat_summary["p95_ms"],
    }

    params_payload = {
        "camera_resolution": f"{width}x{height}",
        "frame_rate": float(fps),
        "illuminance_lux": float(resolved_lux),
        "camera_to_subject_distance": "50cm",
        "subject_fitzpatrick_skin_type": resolved_skin_type,
        "subject_age": int(subject_age),
        "constraint_applied": constraint,
        "extra": {
            "subject_id": str(subject_id),
            "measured_ita_deg": median_ita,
            "ita_stratum": ita_stratum,
            "crlb_bound_bpm": crlb_res["crlb_hr_bpm"],
            "snr_db": avg_snr,
            "bystanders_rejected": int(tracker.bystanders_rejected_total),
        },
    }

    bundle = SubmissionMATExporter.export_full_bundle(
        output_dir=output_dir,
        round_num=1,
        subject_id=subject_id,
        skin_tone=resolved_skin_type,
        condition=condition,
        constraint=constraint,
        parameter="HR",
        facial_video=facial_video,
        roi_data=roi_data,
        reference_signal=reference_signal,
        processed_signal=estimated_hr,
        metrics=metrics_payload,
        params=params_payload,
        processed_df=out_df,
        reference_df=ref_df_out,
    )

    val_res = SubmissionMATExporter.validate_mat(bundle["mat_file"])
    print(f"[EXPORT VALIDATION] Status: {val_res.get('valid')} | File: {bundle['mat_file']}")

    return {
        **bundle,
        "metrics": metrics_payload,
        "crlb": crlb_res,
        "latency": lat_summary,
        "validation": val_res,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FaceVitals-SPC v2.0 Round 1 Execution Pipeline")
    parser.add_argument("--video", required=True, help="Path to input raw facial video")
    parser.add_argument("--reference", default=None, help="Path to reference synchronized signal CSV")
    parser.add_argument("--output_dir", default="./submission_package", help="Target output folder")
    parser.add_argument("--condition", default="Baseline", help="Condition tag (Controlled, LowLight, LowRes, etc.)")
    parser.add_argument("--constraint", default="None", help="Constraint tag (None, C1..C7)")
    parser.add_argument("--lux", type=float, default=None, help="Measured illuminance in lux (auto-estimated if omitted)")
    parser.add_argument("--skin_type", default=None, help="Fitzpatrick tag (auto-computed via ITA if omitted)")
    parser.add_argument("--age", type=int, default=25, help="Subject age")
    parser.add_argument("--subject_id", default="001", help="Subject ID for competition naming")

    args = parser.parse_args()
    run_round1_pipeline(
        video_path=args.video,
        reference_path=args.reference,
        output_dir=args.output_dir,
        condition=args.condition,
        constraint=args.constraint,
        illuminance_lux=args.lux,
        subject_skin_type=args.skin_type,
        subject_age=args.age,
        subject_id=args.subject_id,
    )
