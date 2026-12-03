"""
Generates authentic direct OpenCV model-output frames and publication-grade
scientific evaluation figures for README.md and the IEEE Round 1 Technical Report.

All facial frames show direct pipeline overlays (OpenCV HUD + ROI detections)
saved straight from video frames without artificial UI card wrappers, and strictly
exclude UBFC-rPPG privacy-restricted subjects 21 and 27.
"""

import json
import os
import sys
import zipfile
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_clinical_omniphys import (
    CANONICAL_WINDOW,
    ClinicalNPZDataset,
    bandpass_zero_phase,
    collect_quality_real_recordings,
)
from src.models.omniphys import OmniPhysNet
from src.preprocessing.degradation import PhysicalDegradationSimulator
from src.preprocessing.face_tracker import FacialROITracker
from src.preprocessing.ita import ITASkinClassifier
from src.preprocessing.occlusion import MaskOcclusionDetector
from src.preprocessing.retinex import RetinexDecomposer

CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ASSETS_DIR = ROOT / "docs" / "assets"
RESTRICTED_UBFC = {"subject21", "subject27"}


def _render_svg_plot_to_png(html_str: str, out_png: Path, width: int, height: int) -> None:
    """Render pure white-canvas scientific SVG figure to crisp 2x DPI PNG."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    scratch = ROOT / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    html_file = scratch / f"_plot_{out_png.stem}.html"
    html_file.write_text(html_str, encoding="utf-8")

    url = "file:///" + str(html_file.resolve()).replace("\\", "/")
    cmd = [
        CHROME_EXE,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--force-device-scale-factor=2",
        f"--screenshot={str(out_png.resolve())}",
        f"--window-size={width},{height}",
        url,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if html_file.exists():
        html_file.unlink()
    print(f"Saved scientific plot: {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


def _load_subject_frames(subject_id: str, max_frames: int = 320) -> Tuple[np.ndarray, np.ndarray, float]:
    """Load RGB video clip array and real CMS50E PPG trace for an unrestricted UBFC subject."""
    if subject_id in RESTRICTED_UBFC:
        raise ValueError(f"Restricted subject: {subject_id}")
    ubfc_dir = ROOT / "data" / "ubfc_rppg"
    meta = pd.read_csv(str(ubfc_dir / "metadata.csv"))
    sub_df = meta[meta["subject_id"] == subject_id].sort_values("clip_filename").reset_index(drop=True)
    clips = sub_df["clip_filename"].tolist()[:max_frames]
    ppg = sub_df["ppg_signal"].to_numpy(dtype=np.float32)[:max_frames]

    fps = 30.0
    gt_file = ubfc_dir / "DATASET_2" / subject_id / "ground_truth.txt"
    hr_mean = 80.0
    if gt_file.exists():
        gt = np.loadtxt(str(gt_file))
        if gt.ndim == 2 and gt.shape[0] >= 3:
            dur = float(gt[2, -1] - gt[2, 0])
            if dur > 1.0:
                fps = float((len(gt[2]) - 1) / dur)
            hr_mean = float(np.median(gt[1, : min(len(gt[1]), max_frames)]))

    tmp_avi = ROOT / "scratch" / f"_frame_tmp_{subject_id}.avi"
    tmp_avi.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    with zipfile.ZipFile(str(ubfc_dir / "UBFC-rPPG-Faces.zip"), "r") as zf:
        for fn in clips:
            entry = f"UBFC-rPPG-Faces/{fn}"
            if entry not in zf.namelist():
                entry = fn
            tmp_avi.write_bytes(zf.read(entry))
            cap = cv2.VideoCapture(str(tmp_avi))
            ok, bgr = cap.read()
            cap.release()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
                frames.append(rgb)
    if tmp_avi.exists():
        tmp_avi.unlink()
    return np.array(frames, dtype=np.uint8), ppg, hr_mean


def _render_opencv_hud_frame(
    rgb: np.ndarray,
    tracker_res: Dict = None,
    hud_top: str = "",
    hud_bottom: str = "",
    out_size: int = 384,
) -> np.ndarray:
    """
    Draw crisp OpenCV bounding boxes and telemetry HUD directly onto the frame
    and return BGR image ready for cv2.imwrite.
    """
    h0, w0 = rgb.shape[:2]
    scale = out_size / float(w0)
    upscaled = cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_LANCZOS4)
    bgr = cv2.cvtColor(upscaled, cv2.COLOR_RGB2BGR)

    if tracker_res is not None:
        fx, fy, fw, fh = [int(round(v * scale)) for v in tracker_res["face_box"]]
        if fw > 0 and fh > 0:
            cv2.rectangle(bgr, (fx, fy), (fx + fw, fy + fh), (248, 189, 56), 2, cv2.LINE_AA)
        # BGR colors matching cyan face, green forehead, amber glabella, pink periocular, blue cheeks
        bgr_colors = {
            "forehead": (94, 197, 34),
            "left_forehead": (128, 222, 74),
            "right_forehead": (128, 222, 74),
            "glabella": (21, 204, 250),
            "left_periocular": (182, 114, 244),
            "right_periocular": (182, 114, 244),
            "left_cheek": (250, 165, 96),
            "right_cheek": (250, 165, 96),
        }
        for zn, col in bgr_colors.items():
            if zn in tracker_res["bboxes"]:
                x, y, w, h = [int(round(v * scale)) for v in tracker_res["bboxes"][zn]]
                if w > 2 and h > 2:
                    cv2.rectangle(bgr, (x, y), (x + w, y + h), col, 2, cv2.LINE_AA)

    if hud_top:
        overlay = bgr.copy()
        cv2.rectangle(overlay, (0, 0), (out_size, 28), (15, 23, 42), -1)
        bgr = cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0)
        cv2.putText(bgr, hud_top, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 253, 250), 1, cv2.LINE_AA)

    if hud_bottom:
        overlay = bgr.copy()
        cv2.rectangle(overlay, (0, out_size - 26), (out_size, out_size), (15, 23, 42), -1)
        bgr = cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0)
        cv2.putText(bgr, hud_bottom, (8, out_size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (125, 211, 252), 1, cv2.LINE_AA)

    return bgr


def _load_models(device: torch.device) -> List[OmniPhysNet]:
    ckpt_dir = ROOT / "models" / "checkpoints"
    v3_folds = sorted(ckpt_dir.glob("omniphys_v3_fold*.pt"))
    v2_folds = sorted(ckpt_dir.glob("omniphys_v2_fold*.pt"))
    folds = v3_folds if v3_folds else v2_folds
    if not folds:
        folds = [c for c in [ckpt_dir / "omniphys_v3_rank1_best.pt", ckpt_dir / "omniphys_v2_rank1_best.pt", ckpt_dir / "omniphys_round1_quality_best.pt"] if c.exists()][:1]
    out = []
    for ck in folds:
        m = OmniPhysNet.from_pretrained(str(ck), device=str(device))
        m.eval()
        out.append(m)
    return out


def _svg_polyline(xs: np.ndarray, ys: np.ndarray, x0: float, y0: float, w: float, h: float, ymin: float, ymax: float) -> str:
    pts = []
    for x, y in zip(xs, ys):
        px = x0 + (x - xs[0]) / max(1e-6, xs[-1] - xs[0]) * w
        py = y0 + h - np.clip((y - ymin) / max(1e-6, ymax - ymin), 0.0, 1.0) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def build_direct_roi_frames(models: List[OmniPhysNet], device: torch.device) -> None:
    """Save 4 individual real OpenCV HUD captures on unseen UBFC subjects."""
    subjects = ["ubfc_subject13", "ubfc_subject33", "ubfc_subject37", "ubfc_subject9"]
    wave_pred, wave_ref, psd_bpm, psd_prob, wave_gt_hr, wave_pred_hr = None, None, None, None, 0.0, 0.0

    for idx, sid_npz in enumerate(subjects):
        sid = sid_npz.replace("ubfc_", "")
        npz_path = ROOT / "data" / "cached_features" / "ubfc" / f"{sid_npz}.npz"
        entry = ClinicalNPZDataset.preload_file(npz_path)
        npz_raw = np.load(str(npz_path))
        n_tot = entry["n_frames"]
        win_start = max(0, (n_tot // 2) - (CANONICAL_WINDOW // 2))
        win_end = min(n_tot, win_start + CANONICAL_WINDOW)
        if "gt_hr_trace" in npz_raw and len(npz_raw["gt_hr_trace"]) >= win_end:
            win_gt_hr = float(np.median(npz_raw["gt_hr_trace"][win_start:win_end]))
        else:
            win_gt_hr = float(entry["gt_pr"])

        frames, ppg_raw, _ = _load_subject_frames(sid, max_frames=win_end + 10)
        mid_f = min(len(frames) - 1, win_start + 60)
        tracker = FacialROITracker(detect_interval=1)
        res = tracker.track_and_extract(frames[mid_f])
        ita_deg, _, _ = ITASkinClassifier.compute_ita(res["rois"]["forehead"])
        _, fitz, _ = ITASkinClassifier.ita_to_stratum(ita_deg)

        bx = torch.from_numpy(entry["c28_full"][:, win_start:win_end][None]).to(device)
        bc = torch.from_numpy(entry["cond"][None]).to(device)
        with torch.no_grad():
            p_sum, r_sum, w_sum, sp_sum = None, None, None, None
            for m in models:
                o = m(bx, bc)
                hr_d = o["hr"]
                p_mix = torch.softmax(hr_d["spec_logits"].float(), -1)
                w_logits_p = torch.softmax(hr_d["wave_logits"].float(), -1)
                p_comb = 0.55 * p_mix + 0.45 * w_logits_p
                p_sum = p_comb if p_sum is None else p_sum + p_comb
                r_sum = hr_d["pred"] if r_sum is None else r_sum + hr_d["pred"]
                w_n = (o["waveform"] - o["waveform"].mean(-1, keepdim=True)) / (o["waveform"].std(-1, keepdim=True) + 1e-6)
                w_sum = w_n if w_sum is None else w_sum + w_n
                sp_sum = p_mix if sp_sum is None else sp_sum + p_mix
            p_ens = p_sum / len(models)
            prob_hr, _ = models[0]._decode_probs(p_ens)
            pred_hr = float((0.85 * prob_hr + 0.15 * (r_sum / len(models))).item())

        hud_top = f"{sid.upper()} | {fitz} ITA:{ita_deg:+.1f}deg"
        hud_bot = f"GT:{win_gt_hr:.1f} BPM | PRED:{pred_hr:.1f} BPM"
        bgr_out = _render_opencv_hud_frame(frames[mid_f], res, hud_top=hud_top, hud_bottom=hud_bot, out_size=384)
        out_path = ASSETS_DIR / f"roi_{sid}.png"
        cv2.imwrite(str(out_path), bgr_out)
        print(f"Saved direct OpenCV ROI capture: {out_path} ({hud_top} | {hud_bot})")

        if idx == 0:
            wave_pred = (w_sum / len(models))[0].cpu().numpy()[:300]
            w_r = bandpass_zero_phase(ppg_raw[win_start : win_start + 300])
            wave_ref = (w_r - np.mean(w_r)) / (np.std(w_r) + 1e-6)
            if np.corrcoef(wave_pred, wave_ref)[0, 1] < 0:
                wave_pred = -wave_pred
            psd_bpm = models[0].bin_centres.cpu().numpy()
            psd_prob = (sp_sum / len(models))[0].cpu().numpy()
            wave_gt_hr = win_gt_hr
            wave_pred_hr = pred_hr

    # Save pure scientific BVP waveform + PSD figure (no card UI chrome)
    t_axis = np.linspace(0, 10.0, len(wave_pred))
    pts_ref = _svg_polyline(t_axis, wave_ref, 58, 32, 540, 200, -3.0, 3.0)
    pts_pred = _svg_polyline(t_axis, wave_pred, 58, 32, 540, 200, -3.0, 3.0)
    ymax_psd = max(0.05, float(psd_prob.max()) * 1.18)
    pts_psd = _svg_polyline(psd_bpm, psd_prob, 58, 32, 540, 200, 0.0, ymax_psd)
    gt_x = 58 + (wave_gt_hr - 40.0) / 140.0 * 540.0
    pr_x = 58 + (wave_pred_hr - 40.0) / 140.0 * 540.0
    pear_r = float(np.max([np.corrcoef(np.roll(wave_pred, k)[10:-10], wave_ref[10:-10])[0, 1] for k in range(-6, 7)]))

    t_ticks = "".join(
        f'<line x1="{58 + i*108:.1f}" y1="32" x2="{58 + i*108:.1f}" y2="232" stroke="#e5e7eb" stroke-width="1"/>'
        f'<text x="{58 + i*108:.1f}" y="248" font-size="11" text-anchor="middle" fill="#374151">{i*2}</text>'
        for i in range(6)
    )
    b_ticks = "".join(
        f'<line x1="{58 + (b-40)/140*540:.1f}" y1="32" x2="{58 + (b-40)/140*540:.1f}" y2="232" stroke="#e5e7eb" stroke-width="1"/>'
        f'<text x="{58 + (b-40)/140*540:.1f}" y="248" font-size="11" text-anchor="middle" fill="#374151">{b}</text>'
        for b in [40, 60, 80, 100, 120, 140, 160, 180]
    )

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; padding:12px; background:#ffffff; font-family:"DejaVu Sans",Arial,sans-serif; color:#111827; overflow:hidden; }}
    .row {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
    </style></head><body>
    <div class="row">
      <svg width="625" height="280" viewBox="0 0 625 280">
        <text x="328" y="18" font-size="13" font-weight="600" text-anchor="middle" fill="#111827">Extracted BVP vs. CMS50E Reference PPG (SUBJECT13, lag-r = {pear_r:.2f})</text>
        {t_ticks}
        <line x1="58" y1="132" x2="598" y2="132" stroke="#e5e7eb" stroke-width="1"/>
        <rect x="58" y="32" width="540" height="200" fill="none" stroke="#374151" stroke-width="1.2"/>
        <polyline fill="none" stroke="#9ca3af" stroke-width="1.8" points="{pts_ref}" />
        <polyline fill="none" stroke="#1f77b4" stroke-width="2.1" points="{pts_pred}" />
        <text x="48" y="42" font-size="10.5" text-anchor="end" fill="#374151">+3.0</text>
        <text x="48" y="136" font-size="10.5" text-anchor="end" fill="#374151">0.0</text>
        <text x="48" y="232" font-size="10.5" text-anchor="end" fill="#374151">-3.0</text>
        <text x="328" y="268" font-size="11.5" text-anchor="middle" fill="#111827">Time (s)</text>
        <text x="16" y="132" font-size="11.5" text-anchor="middle" transform="rotate(-90 16,132)" fill="#111827">Normalized BVP (a.u.)</text>
        <rect x="392" y="38" width="198" height="36" fill="#ffffff" fill-opacity="0.9" stroke="#d1d5db"/>
        <line x1="400" y1="50" x2="424" y2="50" stroke="#9ca3af" stroke-width="2"/><text x="430" y="54" font-size="10.5" fill="#111827">CMS50E Finger PPG</text>
        <line x1="400" y1="66" x2="424" y2="66" stroke="#1f77b4" stroke-width="2.2"/><text x="430" y="70" font-size="10.5" fill="#111827">OmniPhysNet v2.1 BVP</text>
      </svg>
      <svg width="625" height="280" viewBox="0 0 625 280">
        <text x="328" y="18" font-size="13" font-weight="600" text-anchor="middle" fill="#111827">71-Bin Spectral Distribution (GT={wave_gt_hr:.1f} BPM, Pred={wave_pred_hr:.1f} BPM)</text>
        {b_ticks}
        <rect x="58" y="32" width="540" height="200" fill="none" stroke="#374151" stroke-width="1.2"/>
        <line x1="{gt_x:.1f}" y1="32" x2="{gt_x:.1f}" y2="232" stroke="#2ca02c" stroke-width="1.8" stroke-dasharray="5,4"/>
        <line x1="{pr_x:.1f}" y1="32" x2="{pr_x:.1f}" y2="232" stroke="#1f77b4" stroke-width="1.8"/>
        <polyline fill="none" stroke="#111827" stroke-width="2.2" points="{pts_psd}" />
        <text x="48" y="42" font-size="10.5" text-anchor="end" fill="#374151">{ymax_psd:.2f}</text>
        <text x="48" y="232" font-size="10.5" text-anchor="end" fill="#374151">0.00</text>
        <text x="328" y="268" font-size="11.5" text-anchor="middle" fill="#111827">Heart Rate Bin Centre (BPM)</text>
        <text x="16" y="132" font-size="11.5" text-anchor="middle" transform="rotate(-90 16,132)" fill="#111827">Posterior Probability</text>
        <rect x="425" y="38" width="165" height="36" fill="#ffffff" fill-opacity="0.9" stroke="#d1d5db"/>
        <line x1="433" y1="50" x2="455" y2="50" stroke="#2ca02c" stroke-width="2" stroke-dasharray="4,3"/><text x="461" y="54" font-size="10.5" fill="#111827">GT: {wave_gt_hr:.1f} BPM</text>
        <line x1="433" y1="66" x2="455" y2="66" stroke="#1f77b4" stroke-width="2"/><text x="461" y="70" font-size="10.5" fill="#111827">Pred: {wave_pred_hr:.1f} BPM</text>
      </svg>
    </div></body></html>"""
    _render_svg_plot_to_png(html, ASSETS_DIR / "bvp_waveform_psd_subject13.png", width=1300, height=305)


def build_direct_stress_frames() -> None:
    """Save authentic step-by-step OpenCV frames for C1 low light, LC-MSR, and C7 mask gating."""
    frames, _, _ = _load_subject_frames("subject30", max_frames=80)
    f0 = frames[30]
    tracker = FacialROITracker(detect_interval=1)
    r_base = tracker.track_and_extract(f0)

    # C1 low light + LC-MSR
    f_low = PhysicalDegradationSimulator.simulate_low_light(f0, target_lux=20.0, auto_exposure=False)
    retinex = RetinexDecomposer(scales=[15, 80, 250], lux_threshold=50.0)
    f_ret = retinex.adapt_illumination(f_low, lux_est=20.0)["norm_rgb"]
    r_ret = tracker.track_and_extract(f_ret)

    # C7 surgical mask + dynamic zero-leakage gate
    fx, fy, fw, fh = [int(v) for v in r_base["face_box"]]
    f_mask = PhysicalDegradationSimulator.simulate_lower_face_mask(f0, (fx, fy, fw, fh), coverage_fraction=0.50)
    r_mask = tracker.track_and_extract(f_mask)
    occ = MaskOcclusionDetector.compute_dynamic_attention({
        "forehead": r_mask["rois"]["forehead"],
        "left_periocular": r_mask["rois"]["left_periocular"],
        "right_periocular": r_mask["rois"]["right_periocular"],
        "left_cheek": r_mask["rois"]["left_cheek"],
        "right_cheek": r_mask["rois"]["right_cheek"],
    })
    att = occ["attention_weights"]

    cv2.imwrite(
        str(ASSETS_DIR / "c1_lowlight_raw.png"),
        _render_opencv_hud_frame(f_low, None, hud_top="C1 STRESS: ~20 LUX INPUT", hud_bottom="RAW LOW-PHOTON SENSOR", out_size=384),
    )
    cv2.imwrite(
        str(ASSETS_DIR / "c1_retinex_restored.png"),
        _render_opencv_hud_frame(f_ret, r_ret, hud_top="LC-MSR RETINEX RESTORED", hud_bottom="7-ZONE LOCK RECOVERED", out_size=384),
    )
    cv2.imwrite(
        str(ASSETS_DIR / "c7_mask_gated.png"),
        _render_opencv_hud_frame(
            f_mask,
            r_mask,
            hud_top="C7 SURGICAL MASK (50% FACE)",
            hud_bottom=f"FH:{att.get('forehead',0):.2f} PO:{att.get('left_periocular',0)+att.get('right_periocular',0):.2f} CHK:{att.get('left_cheek',0)+att.get('right_cheek',0):.2f}",
            out_size=384,
        ),
    )

    # Extract authentic EVM vs Baseline split frame if generated
    evm_mp4 = ROOT / "results" / "submission_package" / "evm_pulse_amplified_demo.mp4"
    tgt_mp4 = ROOT / "results" / "submission_package" / "target_video.mp4"
    if evm_mp4.exists() and tgt_mp4.exists():
        c1 = cv2.VideoCapture(str(tgt_mp4))
        c2 = cv2.VideoCapture(str(evm_mp4))
        for _ in range(45):
            c1.read()
            c2.read()
        ok1, b1 = c1.read()
        ok2, b2 = c2.read()
        c1.release()
        c2.release()
        if ok1 and ok2 and b1 is not None and b2 is not None:
            r1 = cv2.cvtColor(b1, cv2.COLOR_BGR2RGB)
            r2 = cv2.cvtColor(b2, cv2.COLOR_BGR2RGB)
            p1 = _render_opencv_hud_frame(r1, None, hud_top="RAW TARGET FRAME", hud_bottom="SUBJ13 t=1.5s", out_size=384)
            p2 = _render_opencv_hud_frame(r2, None, hud_top="EVM 25x (0.75-2.5 Hz)", hud_bottom="ARTERIAL PULSE CHROMA", out_size=384)
            cv2.imwrite(str(ASSETS_DIR / "evm_subject13_split.png"), np.hstack([p1, p2]))
            print("Saved authentic EVM comparison frame: docs/assets/evm_subject13_split.png")

    print("Saved C1/C7 direct OpenCV frames cleanly.")


def build_benchmark_and_ba_figures(models: List[OmniPhysNet], device: torch.device) -> None:
    bfile = ROOT / "results" / "c1_c7_official_benchmark.json"
    if not bfile.exists():
        print("Skipping benchmark charts (c1_c7_official_benchmark.json missing).")
        return
    bdata = json.loads(bfile.read_text(encoding="utf-8"))
    full_c = bdata.get("full_cohort", {})
    held_c = bdata.get("heldout_disjoint", {})
    ubfc_c = bdata.get("heldout_ubfc", {})

    conds = ["Baseline", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    bars_svg = []
    max_y = max(
        max((full_c.get(c, {}).get("mae_bpm", 0) for c in conds), default=15.0),
        max((held_c.get(c, {}).get("mae_bpm", 0) for c in conds), default=15.0),
        14.0,
    ) * 1.26
    for idx, cid in enumerate(conds):
        gx = 70 + idx * 72
        mf = full_c.get(cid, {}).get("mae_bpm", 0.0)
        mh = held_c.get(cid, {}).get("mae_bpm", 0.0)
        mu = ubfc_c.get(cid, {}).get("mae_bpm", 0.0) if cid in ubfc_c else None
        hf = (mf / max_y) * 205.0
        hh = (mh / max_y) * 205.0
        bars_svg.append(
            f'<rect x="{gx}" y="{235-hf:.1f}" width="18" height="{hf:.1f}" fill="#1f77b4"/>'
            f'<text x="{gx+9}" y="{231-hf:.1f}" font-size="9.5" text-anchor="middle" fill="#1f77b4">{mf:.1f}</text>'
            f'<rect x="{gx+19}" y="{235-hh:.1f}" width="18" height="{hh:.1f}" fill="#2ca02c"/>'
            f'<text x="{gx+28}" y="{231-hh:.1f}" font-size="9.5" text-anchor="middle" fill="#2ca02c">{mh:.1f}</text>'
        )
        if mu is not None:
            hu = (mu / max_y) * 205.0
            bars_svg.append(
                f'<rect x="{gx+38}" y="{235-hu:.1f}" width="16" height="{hu:.1f}" fill="#ff7f0e"/>'
                f'<text x="{gx+46}" y="{231-hu:.1f}" font-size="9" text-anchor="middle" fill="#b45309">{mu:.1f}</text>'
            )
        bars_svg.append(f'<text x="{gx+26}" y="252" font-size="11" text-anchor="middle" fill="#111827">{cid}</text>')

    y_grid = ""
    for val in [0, 4, 8, 12, 16]:
        if val <= max_y:
            yy = 235 - (val / max_y) * 205.0
            y_grid += f'<line x1="60" y1="{yy:.1f}" x2="660" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
            y_grid += f'<text x="53" y="{yy+4:.1f}" font-size="10.5" text-anchor="end" fill="#374151">{val}</text>'

    tk_y = 235 - (11.64 / max_y) * 205.0
    html_bench = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; padding:10px; background:#ffffff; font-family:"DejaVu Sans",Arial,sans-serif; color:#111827; overflow:hidden; }}
    </style></head><body>
      <svg width="690" height="290" viewBox="0 0 690 290" style="width:100%;height:auto">
        <text x="360" y="18" font-size="13.5" font-weight="600" text-anchor="middle" fill="#111827">OmniPhysNet v2.1 Subject MAE Across C1-C7 Protocols vs. Clinical Benchmark</text>
        {y_grid}
        <rect x="60" y="30" width="600" height="205" fill="none" stroke="#374151" stroke-width="1.2"/>
        <line x1="60" y1="{tk_y:.1f}" x2="660" y2="{tk_y:.1f}" stroke="#d62728" stroke-width="1.5" stroke-dasharray="5,4"/>
        {''.join(bars_svg)}
        <text x="360" y="276" font-size="11.5" text-anchor="middle" fill="#111827">IEEE SPC Evaluation Condition</text>
        <text x="18" y="132" font-size="11.5" text-anchor="middle" transform="rotate(-90 18,132)" fill="#111827">Subject-Level MAE (BPM)</text>
        <rect x="70" y="34" width="582" height="22" fill="#ffffff" fill-opacity="0.95" stroke="#d1d5db"/>
        <rect x="78" y="40" width="12" height="10" fill="#1f77b4"/><text x="95" y="49" font-size="10.5" fill="#111827">Full Clinical (192)</text>
        <rect x="200" y="40" width="12" height="10" fill="#2ca02c"/><text x="217" y="49" font-size="10.5" fill="#111827">Held-Out Clinical</text>
        <rect x="322" y="40" width="12" height="10" fill="#ff7f0e"/><text x="339" y="49" font-size="10.5" fill="#111827">Held-Out UBFC</text>
        <line x1="432" y1="45" x2="452" y2="45" stroke="#d62728" stroke-width="1.8" stroke-dasharray="4,3"/><text x="458" y="49" font-size="10.5" fill="#d62728" font-weight="600">Team-Kalman MM-HE (11.64 BPM)</text>
      </svg>
    </body></html>"""
    _render_svg_plot_to_png(html_bench, ASSETS_DIR / "benchmark_c1_c7_mae.png", width=1360, height=580)

    # Scatter & Bland-Altman directly on unseen val windows
    _, val_all = collect_quality_real_recordings(include_ubfc=True)
    ds = ClinicalNPZDataset(val_all, window_size=CANONICAL_WINDOW, stride=150, augment=False)
    dl = DataLoader(ds, batch_size=128, shuffle=False)
    gts, preds = [], []
    with torch.no_grad():
        for b in dl:
            bx, bc = b["c28"].to(device), b["cond"].to(device)
            p_sum, r_sum = None, None
            for m in models:
                o = m(bx, bc)
                hd = o["hr"]
                cw = torch.stack([hd["spec_conf"], hd["bin_conf"], hd["wave_conf"]], -1).clamp(min=1e-3)
                hw = torch.softmax(m.head_fusion_logits.unsqueeze(0) + torch.log(cw), -1)
                pm = hw[:, 0:1]*torch.softmax(hd["spec_logits"].float(),-1) + hw[:, 1:2]*torch.softmax(hd["bin_logits"].float(),-1) + hw[:, 2:3]*torch.softmax(hd["wave_logits"].float(),-1)
                p_sum = pm if p_sum is None else p_sum + pm
                r_sum = hd["pred"] if r_sum is None else r_sum + hd["pred"]
            ep, _ = models[0]._decode_probs(p_sum / len(models))
            preds.append((0.85 * ep + 0.15 * (r_sum / len(models))).cpu().numpy())
            gts.append(b["gt_hr"].numpy())
    gt = np.concatenate(gts)
    pr = np.concatenate(preds)
    bias = float(np.mean(pr - gt))
    sd = float(np.std(pr - gt))
    loa_hi, loa_lo = bias + 1.96 * sd, bias - 1.96 * sd
    mae_all = float(np.mean(np.abs(pr - gt)))
    r_all = float(np.corrcoef(gt, pr)[0, 1])

    sc_pts, ba_pts = [], []
    for g, p in zip(gt[::max(1, len(gt)//260)], pr[::max(1, len(gt)//260)]):
        sx = 58 + (np.clip(g, 45, 165) - 45) / 120.0 * 240.0
        sy = 232 - (np.clip(p, 45, 165) - 45) / 120.0 * 200.0
        sc_pts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3.0" fill="#1f77b4" fill-opacity="0.6"/>')
        mn = 0.5 * (g + p)
        df = p - g
        bx_c = 58 + (np.clip(mn, 45, 165) - 45) / 120.0 * 240.0
        by_c = 132 - np.clip(df, -40, 40) / 40.0 * 100.0
        ba_pts.append(f'<circle cx="{bx_c:.1f}" cy="{by_c:.1f}" r="3.0" fill="#16a34a" fill-opacity="0.6"/>')

    y_bias = 132 - np.clip(bias, -40, 40) / 40.0 * 100.0
    y_hi = 132 - np.clip(loa_hi, -40, 40) / 40.0 * 100.0
    y_lo = 132 - np.clip(loa_lo, -40, 40) / 40.0 * 100.0
    fgap = bdata.get("fairness_gap_heldout", 0.0)

    sc_ticks = "".join(
        f'<text x="{58 + (v-45)/120*240:.1f}" y="248" font-size="10" text-anchor="middle" fill="#374151">{v}</text>'
        f'<text x="50" y="{236 - (v-45)/120*200:.1f}" font-size="10" text-anchor="end" fill="#374151">{v}</text>'
        for v in [50, 80, 110, 140]
    )
    ba_yticks = "".join(
        f'<text x="50" y="{136 - v/40*100:.1f}" font-size="10" text-anchor="end" fill="#374151">{v:+d}</text>'
        for v in [-30, -15, 0, 15, 30]
    )

    html_ba = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; padding:10px; background:#ffffff; font-family:"DejaVu Sans",Arial,sans-serif; color:#111827; overflow:hidden; }}
    .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
    </style></head><body>
    <div class="grid2">
      <svg width="330" height="275" viewBox="0 0 330 275" style="width:100%;height:auto">
        <text x="178" y="18" font-size="12" font-weight="600" text-anchor="middle" fill="#111827">Held-Out Windows (MAE={mae_all:.2f} BPM, r={r_all:.3f})</text>
        <rect x="58" y="32" width="240" height="200" fill="none" stroke="#374151" stroke-width="1.2"/>
        <line x1="58" y1="232" x2="298" y2="32" stroke="#d62728" stroke-width="1.4" stroke-dasharray="4,4"/>
        {sc_ticks}
        {''.join(sc_pts)}
        <text x="178" y="266" font-size="11" text-anchor="middle" fill="#111827">Reference HR (BPM)</text>
        <text x="16" y="132" font-size="11" text-anchor="middle" transform="rotate(-90 16,132)" fill="#111827">Predicted HR (BPM)</text>
      </svg>
      <svg width="330" height="275" viewBox="0 0 330 275" style="width:100%;height:auto">
        <text x="178" y="18" font-size="12" font-weight="600" text-anchor="middle" fill="#111827">Bland-Altman (Bias={bias:+.2f}, Fitz. Gap={fgap:.2f} BPM)</text>
        <rect x="58" y="32" width="240" height="200" fill="none" stroke="#374151" stroke-width="1.2"/>
        <line x1="58" y1="{y_bias:.1f}" x2="298" y2="{y_bias:.1f}" stroke="#111827" stroke-width="1.4"/>
        <line x1="58" y1="{y_hi:.1f}" x2="298" y2="{y_hi:.1f}" stroke="#d62728" stroke-width="1.2" stroke-dasharray="4,4"/>
        <line x1="58" y1="{y_lo:.1f}" x2="298" y2="{y_lo:.1f}" stroke="#d62728" stroke-width="1.2" stroke-dasharray="4,4"/>
        {''.join(f'<text x="{58 + (v-45)/120*240:.1f}" y="248" font-size="10" text-anchor="middle" fill="#374151">{v}</text>' for v in [50, 80, 110, 140])}
        {ba_yticks}
        {''.join(ba_pts)}
        <text x="295" y="{y_hi-4:.1f}" font-size="9" text-anchor="end" fill="#d62728">+1.96SD ({loa_hi:+.1f})</text>
        <text x="295" y="{y_lo+11:.1f}" font-size="9" text-anchor="end" fill="#d62728">-1.96SD ({loa_lo:.1f})</text>
        <text x="178" y="266" font-size="11" text-anchor="middle" fill="#111827">Mean of Method &amp; Reference (BPM)</text>
        <text x="16" y="132" font-size="11" text-anchor="middle" transform="rotate(-90 16,132)" fill="#111827">Error: Pred - Ref (BPM)</text>
      </svg>
    </div></body></html>"""
    _render_svg_plot_to_png(html_ba, ASSETS_DIR / "bland_altman_verified.png", width=1360, height=580)


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove legacy dashboard-card visual if present
    old_card = ASSETS_DIR / "constraints_c1_c7_visual.png"
    if old_card.exists():
        old_card.unlink()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = _load_models(device)
    build_direct_roi_frames(models, device)
    build_direct_stress_frames()
    build_benchmark_and_ba_figures(models, device)
    print("All direct OpenCV frames and scientific figures generated cleanly.")


if __name__ == "__main__":
    main()
