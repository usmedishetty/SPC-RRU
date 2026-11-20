"""
Comprehensive Unit & Integration Test Suite for FaceVitals-SPC v2.0.
Verifies all upgraded modules across Constraints C1-C7, Hybrid Teacher & Distilled
Streaming Student, Continuous-Time Delta-t SSM, Biophysical Priors, CRLB Floor,
Confidence-Gated Router, Fairness Metrics, and Automated .mat/.csv Submission Export.
"""

import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.face_tracker import FacialROITracker
from src.preprocessing.retinex import RetinexDecomposer
from src.preprocessing.ita import ITASkinClassifier
from src.preprocessing.occlusion import MaskOcclusionDetector
from src.preprocessing.degradation import PhysicalDegradationSimulator
from src.classical.filter_bank import PhysiologicalFilterBank
from src.classical.rppg_pos import POSAlgorithm
from src.classical.rppg_chrom import CHROMAlgorithm
from src.classical.rppg_lgi import LGIAlgorithm
from src.classical.rppg_pbv import PBVAlgorithm
from src.preprocessing.evm import EulerianVideoMagnifier
from src.classical.harmonic_estimator import HarmonicCombEstimator, ConfidenceGatedRouter
from src.evaluation.metrics import ClinicalMetricsEngine
from src.evaluation.crlb import CRLBFeasibilityCalculator, CRLBVarianceFloor
from src.models.trace_student import (
    TraceSpaceStudent,
    HybridLocalGlobalTeacher,
    ContinuousTimeDiagonalSSM,
    FaceVitalsMultiTaskLoss,
)
from src.models.biophysical_optics import (
    KubelkaMunkSkinOptics,
    WindkesselBPModel,
    DifferentiableKubelkaMunkPrior,
    DifferentiableWindkesselPrior,
)
from src.submission.mat_exporter import SubmissionMATExporter


def test_retinex_lc_msr_preserves_chromaticity():
    decomposer = RetinexDecomposer(scales=[15, 80])
    # Dim low-light image with known R:G:B ratio (important for Round 2 SpO2)
    frame = np.full((120, 160, 3), [36, 24, 18], dtype=np.uint8)
    res = decomposer.adapt_illumination(frame, lux_est=25.0)
    assert res["norm_rgb"].shape == frame.shape
    assert res["norm_rgb"].dtype == np.uint8
    assert res["blend_beta"] > 0.7  # Engages strongly below 50 lux
    # Linearized R/B ratio must stay invariant under uniform luminance gain
    lin_in = np.power(frame.astype(np.float32) / 255.0, 2.2)
    ratio_in = float(np.mean(lin_in[:, :, 0]) / np.mean(lin_in[:, :, 2]))
    ratio_out = float(np.mean(res["linear_rgb"][:, :, 0]) / np.mean(res["linear_rgb"][:, :, 2]))
    assert abs(ratio_in - ratio_out) / ratio_in < 0.05

    # Backward-compatible API
    out_legacy = decomposer.multi_scale_retinex(frame)
    assert out_legacy.shape == frame.shape


def test_ita_active_conditioning_and_vitiligo():
    light_roi = np.full((32, 32, 3), [220, 180, 160], dtype=np.uint8)
    ita_light, stratum_l, _ = ITASkinClassifier.compute_ita(light_roi)
    assert stratum_l.startswith("ITA-")

    dark_roi = np.full((32, 32, 3), [65, 48, 38], dtype=np.uint8)
    ita_dark, _, _ = ITASkinClassifier.compute_ita(dark_roi)
    assert ita_dark < ita_light

    cond = ITASkinClassifier.compute_conditioning(dark_roi)
    assert cond["e_ita"].shape == (10,)
    assert abs(float(np.sum(cond["patch_weights"])) - 1.0) < 1e-4

    # Synthetic vitiligo split patch: half dark, half depigmented light
    vit_roi = np.concatenate([dark_roi[:, :16, :], light_roi[:, :16, :]], axis=1)
    cond_vit = ITASkinClassifier.compute_conditioning(vit_roi)
    assert cond_vit["vitiligo_detected"] is True
    assert cond_vit["fitzpatrick_type"] == "Vitiligo"


def test_face_tracker_target_lock_and_bystander_rejection():
    tracker = FacialROITracker(reid_cosine_threshold=0.60)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Create distinct textured target face at left-center and distinct bystander at right
    rng1 = np.random.default_rng(1)
    rng2 = np.random.default_rng(2)
    target_patch = rng1.integers(110, 175, (80, 80, 3), dtype=np.uint8)
    bystander_patch = rng2.integers(40, 95, (95, 95, 3), dtype=np.uint8)
    frame[70:150, 60:140] = target_patch
    frame[60:155, 200:295] = bystander_patch

    # Frame 1: enroll target exclusively
    res1 = tracker.track_and_extract(frame, candidate_boxes=[(60, 70, 80, 80)])
    assert res1["locked"] is True
    assert res1["rois"]["forehead"].shape[0] > 0
    assert res1["rois"]["left_periocular"].shape[0] > 0

    # Frame 2: larger bystander appears elsewhere; tracker must stay locked on original target
    res2 = tracker.track_and_extract(frame, candidate_boxes=[(62, 71, 80, 80), (200, 60, 95, 95)])
    assert res2["locked"] is True
    assert res2["bystanders_rejected"] == 1
    assert abs(res2["face_box"][0] - 62) < 15


def test_occlusion_detector_skin_tone_invariant():
    # Dark skin Fitzpatrick V-VI unmasked (previously broken by hardcoded YCrCb boxes!)
    fh_dark = np.full((24, 24, 3), [75, 52, 40], dtype=np.uint8)
    lc_dark = np.full((24, 24, 3), [73, 50, 39], dtype=np.uint8)
    rc_dark = np.full((24, 24, 3), [76, 53, 41], dtype=np.uint8)
    is_masked, _, weights = MaskOcclusionDetector.detect_occlusion(fh_dark, lc_dark, rc_dark)
    assert not is_masked
    assert weights["left_cheek"] > 0.0

    # Masked with blue surgical mask on cheeks
    lc_mask = np.full((24, 24, 3), [50, 150, 220], dtype=np.uint8)
    rc_mask = np.full((24, 24, 3), [50, 150, 220], dtype=np.uint8)
    is_masked_m, _, weights_m = MaskOcclusionDetector.detect_occlusion(fh_dark, lc_mask, rc_mask)
    assert is_masked_m
    assert weights_m["forehead"] == 1.0
    assert weights_m["left_cheek"] == 0.0
    assert weights_m["right_cheek"] == 0.0


def test_physical_degradation_all_constraints():
    frame = np.full((120, 160, 3), 180, dtype=np.uint8)
    dim = PhysicalDegradationSimulator.simulate_low_light(frame, target_lux=30.0, auto_exposure=True)
    assert dim.shape == frame.shape and dim.dtype == np.uint8

    down = PhysicalDegradationSimulator.downsample_resolution(frame, (80, 60), jpeg_quality=55)
    assert down.shape == (60, 80, 3)

    seq = [frame.copy() for _ in range(30)]
    dec, target_fps = PhysicalDegradationSimulator.decimate_temporal(seq, 30.0, 10.0, mode="boxcar")
    assert len(dec) == 10 and target_fps == 10.0

    wrinkled = PhysicalDegradationSimulator.simulate_aging_wrinkles(frame, intensity=0.3)
    assert wrinkled.shape == frame.shape and np.std(wrinkled) > 0.0

    masked = PhysicalDegradationSimulator.simulate_lower_face_mask(frame, (40, 20, 80, 80), coverage_fraction=0.45)
    assert masked.shape == frame.shape


def test_filter_bank_pos_chrom_and_harmonic_router():
    fb = PhysiologicalFilterBank(fps=30.0, low_hz=0.7, high_hz=3.0)
    t = np.linspace(0, 10, 300)
    sig = np.sin(2 * np.pi * 1.25 * t) + 0.3 * np.sin(2 * np.pi * 2.50 * t) + 0.5 * np.sin(2 * np.pi * 10.0 * t)
    filtered = fb.filter_batch(sig)
    assert len(filtered) == len(sig) and np.std(filtered) < np.std(sig)

    cardiac = 0.02 * np.sin(2 * np.pi * 1.3 * t)
    rgb_traces = np.stack([
        180.0 + cardiac * 180.0,
        140.0 + cardiac * 2.0 * 140.0,
        110.0 + cardiac * 0.5 * 110.0,
    ], axis=-1)
    assert len(POSAlgorithm(fps=30.0).extract_bvp(rgb_traces)) == 300
    assert len(CHROMAlgorithm(fps=30.0).extract_bvp(rgb_traces)) == 300

    estimator = HarmonicCombEstimator(fps=30.0)
    res = estimator.estimate_hr(np.sin(2 * np.pi * 1.25 * t) + 0.3 * np.sin(2 * np.pi * 2.50 * t))
    assert abs(res["hr_bpm"] - 75.0) < 1.5

    # Router modes: DEEP, FALLBACK, ABSTAIN
    router = ConfidenceGatedRouter()
    r_deep = router.route(75.0, 1.2, 74.8, 10.0, 1.0, track_confidence=0.95, valid_roi_fraction=1.0)
    assert r_deep["mode"] == ConfidenceGatedRouter.MODE_DEEP

    r_fb = router.route(75.0, 25.0, 74.5, -5.0, 1.5, track_confidence=0.4, valid_roi_fraction=0.5)
    assert r_fb["mode"] == ConfidenceGatedRouter.MODE_FALLBACK

    r_abs = router.route(75.0, 1.2, 74.8, 10.0, 1.0, track_confidence=0.0, valid_roi_fraction=0.0)
    assert r_abs["mode"] == ConfidenceGatedRouter.MODE_ABSTAIN
    assert np.isnan(r_abs["hr_bpm"])


def test_crlb_floor_and_biophysical_priors():
    bound_clean = CRLBFeasibilityCalculator.compute_bound(snr_db=10.0, window_sec=8.0, fps=30.0)
    assert not bound_clean["is_physically_infeasible"]
    assert bound_clean["crlb_hr_bpm"] < 2.0

    floor = CRLBVarianceFloor()
    crlb_v = torch.tensor([1.5, 4.0])
    cal = floor(torch.tensor([-5.0, 0.5]), crlb_v)
    assert torch.all(cal["var"] >= crlb_v)

    optics = KubelkaMunkSkinOptics()
    r_norm = optics.forward_reflectance(c_mel=0.3, v_blood=0.03, spo2=0.98)
    assert len(r_norm) == 3 and np.all(r_norm >= 0.0) and np.all(r_norm <= 1.0)

    km_prior = DifferentiableKubelkaMunkPrior()
    prior_spo2, km_loss = km_prior(torch.tensor([97.5, 95.0]), torch.tensor([0.6, 0.8]), torch.tensor([0.5, 0.7]), torch.tensor([0.4, -0.4]))
    assert torch.all((prior_spo2 >= 70.0) & (prior_spo2 <= 100.0)) and km_loss.item() >= 0.0

    wk_prior = DifferentiableWindkesselPrior()
    _, wk_loss = wk_prior(torch.tensor([122.0, 130.0]), torch.tensor([78.0, 84.0]), torch.sin(torch.linspace(0, 12, 60)).unsqueeze(0).repeat(2, 1))
    assert wk_loss.item() >= 0.0

    t = np.linspace(0, 5, 150)
    feats = WindkesselBPModel.extract_sdppg_features(np.sin(2 * np.pi * 1.2 * t), fps=30.0)
    sbp, dbp = WindkesselBPModel.estimate_blood_pressure(feats)
    assert sbp > dbp


def test_ssm_streaming_equivalence_teacher_student_and_multitask_loss():
    # 1. Verify O(1) streaming SSM step matches full sequence scan identically
    ssm = ContinuousTimeDiagonalSSM(d_model=16, d_state=8)
    x_seq = torch.randn(2, 16, 12)
    dt_seq = torch.full((2, 12), 0.1)  # 10 fps C5 interval
    y_full, h_full = ssm(x_seq, delta_t=dt_seq)

    h_step = torch.zeros(2, 16, 8)
    ys = []
    for t_i in range(12):
        y_t, h_step = ssm.step(x_seq[:, :, t_i], h_step, dt_seq[:, t_i])
        ys.append(y_t)
    y_stream = torch.stack(ys, dim=-1)
    assert torch.allclose(y_full, y_stream, atol=1e-5)
    assert torch.allclose(h_full, h_step, atol=1e-5)

    # 2. Hybrid Local-Global Teacher forward pass
    teacher = HybridLocalGlobalTeacher(in_channels=6, d_model=32, cond_dim=10, hemo_dim=64, tex_dim=16)
    x_vid = torch.randn(4, 6, 30, 8, 8)
    e_ita = torch.randn(4, 10)
    t_out = teacher(x_vid, e_ita)
    assert t_out["waveform"].shape == (4, 30)
    assert torch.all(t_out["sbp"]["pred"] > t_out["dbp"]["pred"])

    # 3. Distilled TraceSpaceStudent forward + full Multi-Task Loss backward pass
    student = TraceSpaceStudent(num_patches=16, metadata_dim=5, latent_dim=64)
    x_tr = torch.randn(4, 48, 30)
    meta = torch.tensor([
        [1.0, 1.0, 1.0, 0.0, 0.6],
        [0.1, 0.33, 0.1, 1.0, -0.6],
        [0.8, 0.5, 0.5, 0.0, 0.1],
        [0.2, 0.33, 0.2, 1.0, -0.3],
    ])
    s_out = student(x_tr, meta)
    assert s_out["waveform"].shape == (4, 30)
    assert torch.all(s_out["sbp"]["pred"] > s_out["dbp"]["pred"])
    assert torch.all(s_out["hr"]["var"] >= s_out["hr"]["crlb_var"])

    criterion = FaceVitalsMultiTaskLoss()
    targets = {
        "bvp": torch.randn(4, 30),
        "hr": torch.tensor([72.0, 85.0, 64.0, 92.0]),
        "spo2": torch.tensor([98.0, 96.5, 99.0, 95.0]),
        "sbp": torch.tensor([118.0, 128.0, 112.0, 134.0]),
        "dbp": torch.tensor([76.0, 82.0, 72.0, 86.0]),
        "fitzpatrick_stratum": torch.tensor([0, 5, 2, 4]),
        "ita_norm": meta[:, 4],
    }
    losses = criterion(s_out, targets, round_mask=(1, 1, 1), teacher_outputs=t_out)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_metrics_fairness_and_mat_bundle_export(tmp_path):
    y_true = np.array([70.0, 75.0, 80.0, 85.0])
    y_pred = np.array([71.0, 74.0, 81.5, 83.5])
    fair = ClinicalMetricsEngine.compute_fitzpatrick_fairness_matrix(
        y_true, y_pred, ["TypeI", "TypeI", "TypeVI", "TypeVI"]
    )
    assert "fairness_gap_delta_fitz" in fair
    assert abs(fair["fairness_gap_delta_fitz"] - 0.5) < 1e-4

    cmat = ClinicalMetricsEngine.compute_constraint_matrix(y_true, y_pred, ["None", "None", "C1", "C1"])
    assert cmat["C1"]["degradation_ratio"] > 0.0

    lat = ClinicalMetricsEngine.compute_latency_summary([12.1, 14.5, 16.2, 18.0], budget_ms=20.0)
    assert lat["within_budget"] is True

    fname = SubmissionMATExporter.build_subject_filename("14", "TypeV", "LowLight", "HR", "csv")
    assert fname == "Subject014_TypeV_LowLight_HR.csv"

    out_file = str(tmp_path / "Round1_Baseline_None.mat")
    video = np.random.randint(0, 255, (30, 60, 80, 3), dtype=np.uint8)
    roi_data = np.zeros((30, 3, 4), dtype=np.int32)
    ref = np.full(30, 72.0)
    proc = np.full(30, 71.8)
    metrics = {"MAE": 0.2, "RMSE": 0.2, "Pearson_r": 0.99, "BlandAltman_LoA": [-0.5, 0.5]}
    params = {
        "camera_resolution": "80x60",
        "frame_rate": 30.0,
        "illuminance_lux": 300.0,
        "camera_to_subject_distance": "50cm",
        "subject_fitzpatrick_skin_type": "TypeIII",
        "subject_age": 25,
        "constraint_applied": "None",
    }
    SubmissionMATExporter.export_mat(out_file, video, roi_data, ref, proc, metrics, params)
    val = SubmissionMATExporter.validate_mat(out_file)
    assert val["valid"] is True and val["num_frames"] == 30


def test_lgi_pbv_and_evm_algorithms(tmp_path):
    # Test LGI & PBV on synthetic RGB traces
    t = np.linspace(0, 5, 150)
    pulse = 3.0 * np.sin(2 * np.pi * 1.2 * t)
    rgb_trace = np.column_stack([
        140 + pulse * 0.5,
        160 + pulse,
        200 + pulse * 0.8,
    ])
    
    bvp_lgi = LGIAlgorithm.extract_bvp(rgb_trace)
    assert len(bvp_lgi) == 150
    assert np.all(np.isfinite(bvp_lgi))
    
    bvp_pbv = PBVAlgorithm.extract_bvp(rgb_trace)
    assert len(bvp_pbv) == 150
    assert np.all(np.isfinite(bvp_pbv))
    
    # Test EVM on a short synthetic video
    vid_in = str(tmp_path / "evm_in.mp4")
    vid_out = str(tmp_path / "evm_out.mp4")
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(vid_in, fourcc, 30.0, (64, 64))
    for i in range(30):
        frame = np.full((64, 64, 3), [120, 140, 180], dtype=np.uint8)
        out.write(frame)
    out.release()
    
    evm = EulerianVideoMagnifier(lowcut_hz=0.7, highcut_hz=3.0, amplification_factor=10.0, pyramid_levels=2)
    res = evm.magnify_video(vid_in, vid_out, fps_override=30.0)
    assert res is True
    assert os.path.exists(vid_out)
