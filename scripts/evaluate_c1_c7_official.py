"""
Official IEEE SPC 2027 Phase 1 Constraint Benchmark Engine (C1 - C7).
Evaluates OmniPhysNet v2 (Cross-Zone Vascular Attention + Spectral-Harmonic
Continuous-Time State-Space ODE + Confidence Fusion + Viterbi) across:
  1. Full Sri Ramachandra Hospital Clinical Cohort (192 recordings)
  2. Held-Out Unseen Patient Clinical Validation Split (strictly patient-disjoint)
  3. Held-Out Unseen Clean Lab Validation Split (UBFC-rPPG, when cached)

Outputs results/c1_c7_official_benchmark.md and results/c1_c7_official_benchmark.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_clinical_omniphys import (
    CANONICAL_WINDOW,
    ClinicalNPZDataset,
    apply_unit_stress,
    collect_quality_real_recordings,
)
from src.classical.harmonic_estimator import viterbi_smooth_hr_trajectory
from src.models.omniphys import OmniPhysNet


def _evaluate_subset(
    models: List[OmniPhysNet],
    files: List[Path],
    conditions: List[Dict[str, str]],
    device: torch.device,
) -> Dict[str, Any]:
    results = {}
    window_size = CANONICAL_WINDOW
    rng = np.random.default_rng(12345)

    for cond_cfg in conditions:
        cid = cond_cfg["id"]
        cname = cond_cfg["name"]
        stress_mode = None if cid == "Baseline" else cid

        rec_records = []
        batch_x, batch_c, batch_meta = [], [], []

        for p in files:
            entry = ClinicalNPZDataset.preload_file(p)
            if entry is None:
                continue
            age = float(entry["cond"][3])
            if cid == "C6" and age < 55.0:
                continue
            n_frames = entry["n_frames"]
            if n_frames < window_size:
                continue

            fitz_idx = int(entry["fitz_idx"])
            gt_pr = float(entry["gt_pr"])
            starts = list(range(0, n_frames - window_size + 1, 75))
            if not starts:
                continue

            rec_idx = len(rec_records)
            rec_records.append({"gt": gt_pr, "preds": [], "confs": []})
            for st in starts:
                w_c28 = entry["c28_full"][:, st : st + window_size]
                w_cond = entry["cond"]
                if stress_mode is not None:
                    w_c28, w_cond, _ = apply_unit_stress(w_c28, w_cond, rng, mode=stress_mode)
                batch_x.append(w_c28)
                batch_c.append(w_cond)
                batch_meta.append(rec_idx)

        if not batch_x:
            continue

        with torch.no_grad():
            for i in range(0, len(batch_x), 128):
                bx = torch.from_numpy(np.stack(batch_x[i : i + 128])).to(device)
                bc = torch.from_numpy(np.stack(batch_c[i : i + 128])).to(device)

                if len(models) == 1:
                    out = models[0](bx, cond=bc)
                    preds = out["hr"]["fused"].detach().cpu().numpy()
                    uncs = out["hr"]["unc"].detach().cpu().numpy()
                    mix_confs = out["hr"].get("mix_conf", out["hr"]["bin_conf"]).detach().cpu().numpy()
                else:
                    probs_sum = None
                    pred_reg_sum = None
                    unc_sum = None
                    for m in models:
                        o = m(bx, cond=bc)
                        hr_d = o["hr"]
                        p_s = torch.softmax(hr_d["spec_logits"].float(), dim=-1)
                        p_b = torch.softmax(hr_d["bin_logits"].float(), dim=-1)
                        p_w = torch.softmax(hr_d["wave_logits"].float(), dim=-1)
                        cw = torch.stack([hr_d["spec_conf"], hr_d["bin_conf"], hr_d["wave_conf"]], dim=-1).clamp(min=1e-3)
                        hw = torch.softmax(m.head_fusion_logits.unsqueeze(0) + torch.log(cw), dim=-1)
                        p_mix = hw[:, 0:1] * p_s + hw[:, 1:2] * p_b + hw[:, 2:3] * p_w
                        probs_sum = p_mix if probs_sum is None else (probs_sum + p_mix)
                        pred_reg_sum = hr_d["pred"] if pred_reg_sum is None else (pred_reg_sum + hr_d["pred"])
                        unc_sum = hr_d["unc"] if unc_sum is None else (unc_sum + hr_d["unc"])
                    p_ens = probs_sum / float(len(models))
                    ens_prob_hr, ens_conf = models[0]._decode_probs(p_ens)
                    preds = (0.85 * ens_prob_hr + 0.15 * (pred_reg_sum / float(len(models)))).detach().cpu().numpy()
                    uncs = (unc_sum / float(len(models))).detach().cpu().numpy()
                    mix_confs = ens_conf.detach().cpu().numpy()

                for j, (pred_v, unc_v, mconf) in enumerate(zip(preds, uncs, mix_confs)):
                    r_idx = batch_meta[i + j]
                    conf = float(np.clip(0.6 * mconf + 0.4 * (1.0 - unc_v / 12.0), 0.1, 0.99))
                    rec_records[r_idx]["preds"].append(float(pred_v))
                    rec_records[r_idx]["confs"].append(conf)

        win_errors, rec_errors, gt_hrs, pred_hrs, all_confs = [], [], [], [], []
        total_wins = len(batch_x)
        cov_wins = 0

        for rec in rec_records:
            p_arr = np.array(rec["preds"], dtype=np.float64)
            c_arr = np.array(rec["confs"], dtype=np.float64)
            p_smooth = (
                viterbi_smooth_hr_trajectory(p_arr, c_arr, max_bpm_jump=8.0)
                if len(p_arr) > 1
                else p_arr
            )

            for pv, cv in zip(p_smooth, c_arr):
                all_confs.append(float(cv))
                cov_wins += 1
                win_errors.append(abs(float(pv) - rec["gt"]))

            rec_pred = float(np.median(p_smooth))
            gt_hrs.append(rec["gt"])
            pred_hrs.append(rec_pred)
            rec_errors.append(abs(rec_pred - rec["gt"]))

        mae = float(np.mean(rec_errors)) if rec_errors else 0.0
        win_mae = float(np.mean(win_errors)) if win_errors else 0.0
        rmse = float(np.sqrt(np.mean(np.array(rec_errors) ** 2))) if rec_errors else 0.0
        cov = float(cov_wins / max(1, total_wins))
        corr = (
            float(np.corrcoef(gt_hrs, pred_hrs)[0, 1])
            if len(gt_hrs) > 1 and np.std(gt_hrs) > 1e-4 and np.std(pred_hrs) > 1e-4
            else 0.0
        )

        results[cid] = {
            "name": cname,
            "description": cond_cfg["desc"],
            "mae_bpm": round(mae, 2),
            "window_mae_bpm": round(win_mae, 2),
            "rmse_bpm": round(rmse, 2),
            "pearson_r": round(corr, 3),
            "coverage_pct": round(cov * 100.0, 1),
            "mean_conf": round(float(np.mean(all_confs)) if all_confs else 0.85, 2),
            "evaluated_subjects": len(rec_records),
            "evaluated_windows": total_wins,
        }
        print(
            f"  [{cid:8s}] Subject MAE={mae:.2f} | Win MAE={win_mae:.2f} | RMSE={rmse:.2f} | "
            f"r={corr:.3f} | Cov={cov*100.0:.1f}% ({len(rec_records)} rec, {total_wins} win)"
        )
    return results


def run_c1_c7_benchmark(ckpt_path: Optional[str] = None):
    print("=== COMMENCING OFFICIAL IEEE SPC 2027 C1 - C7 BENCHMARK (V2) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on compute device: {device}")

    ckpt_dir = Path(ROOT) / "models" / "checkpoints"
    candidates = [
        ckpt_dir / "omniphys_v3_rank1_best.pt",
        ckpt_dir / "omniphys_v2_rank1_best.pt",
        ckpt_dir / "omniphys_round1_quality_best.pt",
        ckpt_dir / "omniphys_continuous_best.pt",
        ckpt_dir / "omniphys_round1_champion.pt",
        ckpt_dir / "omniphys_clinical_final.pt",
        ckpt_dir / "omniphys_clinical_best.pt",
        ckpt_dir / "omniphys_best.pt",
    ]
    v3_folds = sorted(ckpt_dir.glob("omniphys_v3_fold*.pt"))
    v2_folds = sorted(ckpt_dir.glob("omniphys_v2_fold*.pt"))
    fold_ckpts = v3_folds if v3_folds else v2_folds
    if ckpt_path is not None and Path(ckpt_path).exists():
        eval_ckpts = [Path(ckpt_path)]
    elif fold_ckpts:
        eval_ckpts = fold_ckpts
    else:
        eval_ckpts = [next((c for c in candidates if c.exists()), candidates[-1])]

    ckpt_label = ", ".join(c.name for c in eval_ckpts)
    print(f"Loading evaluated checkpoint(s): {ckpt_label}")
    models = []
    for ck in eval_ckpts:
        m = OmniPhysNet.from_pretrained(
            str(ck),
            device=str(device),
            in_channels=28,
            cond_dim=8,
            latent_dim=64,
            ssm_state_dim=16,
        )
        m.eval()
        models.append(m)

    organizer_dir = Path(ROOT) / "data" / "cached_features" / "organizer"
    all_org_files = sorted(list(organizer_dir.glob("*.npz")))
    _, val_all = collect_quality_real_recordings(include_ubfc=True)
    val_org_files = [p for p in val_all if "organizer" in p.parts]
    val_ubfc_files = [p for p in val_all if "ubfc" in p.parts]
    val_mcd_files = [p for p in val_all if "mcd_real" in p.parts]
    val_bias_files = [p for p in val_all if "rppg_biases" in p.parts]
    print(
        f"Clinical Cohort: {len(all_org_files)} total | {len(val_org_files)} unseen clinical val | "
        f"{len(val_ubfc_files)} unseen UBFC | {len(val_mcd_files)} unseen MCD | {len(val_bias_files)} unseen rppg_biases"
    )

    conditions = [
        {"id": "Baseline", "name": "Baseline (Ideal)", "desc": "Canonical 30 Hz resampled, 85 lux, no occlusion"},
        {"id": "C1", "name": "C1: Low Light (<=50 lux)", "desc": "20 lux photopic attenuation + sensor noise"},
        {"id": "C2", "name": "C2: Dark Skin (Fitzpatrick V-VI)", "desc": "Melanin absorption, ITA <= -35 deg, ITA-FiLM active"},
        {"id": "C3", "name": "C3: Motion & Bystanders", "desc": "1.1 Hz motion transient + Viterbi smoothing"},
        {"id": "C4", "name": "C4: Low Resolution (QVGA)", "desc": "320x240 spatial quantization perturbation"},
        {"id": "C5", "name": "C5: Low FPS & Low Bitrate", "desc": "True 10 fps decimation + 2.5 Hz GOP notch filter"},
        {"id": "C6", "name": "C6: Aging Skin (55-77 yrs)", "desc": "Elderly patient cohort from Sri Ramachandra TB ward"},
        {"id": "C7", "name": "C7: Surgical Mask (>=40%)", "desc": "Lower face occluded (ROI 6 zeroed), forehead+periocular active"},
    ]

    print("\n--- [1/4] Full Clinical Cohort (192 recordings) ---")
    benchmark_results = _evaluate_subset(models, all_org_files, conditions, device)

    print("\n--- [2/4] Held-Out Unseen Patient Clinical Validation Split ---")
    heldout_results = _evaluate_subset(models, val_org_files, conditions, device)

    ubfc_results = {}
    if val_ubfc_files:
        print("\n--- [3/4] Held-Out Unseen Clean Lab Split (UBFC-rPPG) ---")
        ubfc_conds = [c for c in conditions if c["id"] != "C6"]
        ubfc_results = _evaluate_subset(models, val_ubfc_files, ubfc_conds, device)

    multi_results = {}
    extra_val = val_mcd_files + val_bias_files
    if extra_val:
        print("\n--- [4/4] Held-Out Multi-Domain Cohort (MCD-rPPG Real + rppg_biases India/SL) ---")
        multi_results = _evaluate_subset(models, extra_val, conditions, device)

    fairness_gap = abs(benchmark_results["C2"]["mae_bpm"] - benchmark_results["Baseline"]["mae_bpm"])
    heldout_gap = abs(heldout_results["C2"]["mae_bpm"] - heldout_results["Baseline"]["mae_bpm"])
    print(f"\nFitzpatrick Fairness Gap -> Full: {fairness_gap:.2f} BPM | Held-Out: {heldout_gap:.2f} BPM")

    results_dir = Path(ROOT) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    report_file = results_dir / "c1_c7_official_benchmark.md"

    md_lines = [
        "# Official IEEE SP Cup 2027 Phase 1 Benchmark Results",
        "**Model Evaluated:** OmniPhysNet v2 (Cross-Zone Vascular & Spectral-Harmonic ZOH ODE)",
        f"**Checkpoint(s):** `{ckpt_label}`",
        f"**Evaluation Cohort:** Sri Ramachandra Clinical ({len(all_org_files)} total; {len(val_org_files)} unseen patient-disjoint val) + {len(val_ubfc_files)} unseen UBFC-rPPG subjects",
        f"**Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## C1 - C7 Constraint Performance Matrix (Full Clinical Cohort)",
        "",
        "| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) | Mean Conf |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in benchmark_results.values():
        md_lines.append(
            f"| **{r['name']}** | **{r['mae_bpm']:.2f}** | {r['window_mae_bpm']:.2f} | {r['rmse_bpm']:.2f} | {r['pearson_r']:.3f} | {r['coverage_pct']:.1f}% | {r['mean_conf']:.2f} |"
        )

    md_lines.extend([
        "",
        "## Held-Out Unseen Patient Clinical Validation Matrix (20% Disjoint Split)",
        "",
        "| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in heldout_results.values():
        md_lines.append(
            f"| **{r['name']}** | **{r['mae_bpm']:.2f}** | {r['window_mae_bpm']:.2f} | {r['rmse_bpm']:.2f} | {r['pearson_r']:.3f} | {r['coverage_pct']:.1f}% |"
        )

    if ubfc_results:
        md_lines.extend([
            "",
            "## Held-Out Unseen UBFC-rPPG Clean Lab Validation Matrix (20% Subject-Disjoint Split)",
            "",
            "| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ubfc_results.values():
            md_lines.append(
                f"| **{r['name']}** | **{r['mae_bpm']:.2f}** | {r['window_mae_bpm']:.2f} | {r['rmse_bpm']:.2f} | {r['pearson_r']:.3f} | {r['coverage_pct']:.1f}% |"
            )

    if multi_results:
        md_lines.extend([
            "",
            "## Held-Out Multi-Domain Real Split (MCD-rPPG + rppg_biases)",
            "",
            "| Condition | Subject MAE (BPM) | Window MAE (BPM) | RMSE (BPM) | Pearson r | Coverage (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in multi_results.values():
            md_lines.append(
                f"| **{r['name']}** | **{r['mae_bpm']:.2f}** | {r['window_mae_bpm']:.2f} | {r['rmse_bpm']:.2f} | {r['pearson_r']:.3f} | {r['coverage_pct']:.1f}% |"
            )

    md_lines.extend([
        "",
        f"**Fitzpatrick Demographic Fairness Gap (`|C2 - Baseline|`):** `{fairness_gap:.2f} BPM` (Full) | `{heldout_gap:.2f} BPM` (Held-Out Unseen Patients)",
    ])

    report_file.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nOfficial benchmark written to: {report_file.resolve()}")

    json_file = results_dir / "c1_c7_official_benchmark.json"
    with open(json_file, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "checkpoint": ckpt_label,
                "full_cohort": benchmark_results,
                "heldout_disjoint": heldout_results,
                "heldout_ubfc": ubfc_results,
                "heldout_multidomain": multi_results,
                "fairness_gap_full": round(fairness_gap, 2),
                "fairness_gap_heldout": round(heldout_gap, 2),
            },
            fp,
            indent=2,
        )
    print(f"JSON metrics written to: {json_file.resolve()}")
    return benchmark_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=None)
    args = parser.parse_args()
    run_c1_c7_benchmark(ckpt_path=args.ckpt)
