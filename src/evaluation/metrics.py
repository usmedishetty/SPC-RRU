"""
Clinical Evaluation Metrics, Fairness Stratification & Edge Latency Matrix Engine.
Implements IEEE SPC 2027 evaluation reporting:
  - Overall MAE, RMSE, Pearson r, Bland-Altman Bias & 95% LoA, Cluster Bootstrap CI
  - Fitzpatrick I-VI Stratified MAE & Fairness Gap Delta_Fitz (Constraint C2)
  - Constraint-Stratified MAE & Degradation Ratios across C1-C7
  - CRLB 95% CI Empirical Coverage & Edge Latency (p50 / p95 / p99 ms)
"""

import numpy as np
from typing import Dict, List, Any, Optional


class ClinicalMetricsEngine:
    """
    Computes biomedical accuracy, demographic fairness, constraint robustness,
    calibration, and edge-latency statistics for IEEE SPC 2027 reports.
    """

    @staticmethod
    def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if not np.any(mask):
            return float("nan")
        return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))

    @staticmethod
    def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if not np.any(mask):
            return float("nan")
        return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))

    @staticmethod
    def compute_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        yt, yp = y_true[mask], y_pred[mask]
        if len(yt) < 2 or np.std(yt) < 1e-6 or np.std(yp) < 1e-6:
            return 0.0
        r = np.corrcoef(yt, yp)[0, 1]
        return float(r) if not np.isnan(r) else 0.0

    @staticmethod
    def compute_bland_altman(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        diffs = y_true[mask] - y_pred[mask]
        if len(diffs) == 0:
            return {"mean_bias": 0.0, "std_diff": 0.0, "loa_lower": 0.0, "loa_upper": 0.0, "loa_vector": [0.0, 0.0]}
        mean_bias = float(np.mean(diffs))
        std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
        loa_lower = float(mean_bias - 1.96 * std_diff)
        loa_upper = float(mean_bias + 1.96 * std_diff)
        return {
            "mean_bias": mean_bias,
            "std_diff": std_diff,
            "loa_lower": loa_lower,
            "loa_upper": loa_upper,
            "loa_vector": [loa_lower, loa_upper],
        }

    @staticmethod
    def compute_cluster_bootstrap_ci(
        errors_by_subject: Dict[str, List[float]],
        n_boot: int = 1000,
        seed: int = 42,
    ) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        sub_ids = list(errors_by_subject.keys())
        N = len(sub_ids)
        if N == 0:
            return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

        boot_means = []
        for _ in range(n_boot):
            sampled_subs = rng.choice(sub_ids, size=N, replace=True)
            sampled_errs = [e for sid in sampled_subs for e in errors_by_subject[sid]]
            if len(sampled_errs) > 0:
                boot_means.append(float(np.mean(sampled_errs)))

        if not boot_means:
            return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

        return {
            "mean": float(np.mean(boot_means)),
            "ci_lower": float(np.percentile(boot_means, 2.5)),
            "ci_upper": float(np.percentile(boot_means, 97.5)),
        }

    @staticmethod
    def compute_percentage_within_tolerance(y_true: np.ndarray, y_pred: np.ndarray, tolerance: float) -> float:
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if not np.any(mask):
            return 0.0
        return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) <= tolerance) * 100.0)

    @classmethod
    def compute_fitzpatrick_fairness_matrix(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        skin_types: List[str],
    ) -> Dict[str, Any]:
        """
        Computes Fitzpatrick-stratified MAE/RMSE and Fairness Gap:
            Delta_Fitz = max_g(MAE_g) - min_g(MAE_g)
        """
        strata_arr = np.asarray(skin_types)
        per_stratum: Dict[str, Dict[str, float]] = {}
        maes = []
        for s in sorted(set(skin_types)):
            idx = strata_arr == s
            mae_s = cls.compute_mae(y_true[idx], y_pred[idx])
            rmse_s = cls.compute_rmse(y_true[idx], y_pred[idx])
            per_stratum[str(s)] = {"mae": mae_s, "rmse": rmse_s, "count": int(np.sum(idx))}
            if np.isfinite(mae_s):
                maes.append(mae_s)

        fairness_gap = float(max(maes) - min(maes)) if len(maes) >= 2 else 0.0
        worst_mae = float(max(maes)) if maes else float("nan")
        return {
            "per_stratum": per_stratum,
            "fairness_gap_delta_fitz": fairness_gap,
            "worst_stratum_mae": worst_mae,
        }

    @classmethod
    def compute_constraint_matrix(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        constraints: List[str],
        baseline_tag: str = "None",
    ) -> Dict[str, Any]:
        """
        Computes Constraint-Stratified MAE/RMSE (C1-C7) and Degradation Ratio vs Baseline.
        """
        c_arr = np.asarray(constraints)
        per_constraint: Dict[str, Dict[str, float]] = {}
        for c in sorted(set(constraints)):
            idx = c_arr == c
            per_constraint[str(c)] = {
                "mae": cls.compute_mae(y_true[idx], y_pred[idx]),
                "rmse": cls.compute_rmse(y_true[idx], y_pred[idx]),
                "count": int(np.sum(idx)),
            }

        base_mae = per_constraint.get(baseline_tag, {}).get("mae", float("nan"))
        if np.isfinite(base_mae) and base_mae > 1e-6:
            for c, d in per_constraint.items():
                d["degradation_ratio"] = float(d["mae"] / base_mae)
        return per_constraint

    @staticmethod
    def compute_crlb_coverage(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_std: np.ndarray,
        z_score: float = 1.96,
    ) -> float:
        """Fraction of reference targets falling within predicted +/- 1.96*sigma_CRLB."""
        mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(y_std)
        if not np.any(mask):
            return 0.0
        inside = np.abs(y_true[mask] - y_pred[mask]) <= (z_score * y_std[mask])
        return float(np.mean(inside))

    @staticmethod
    def compute_latency_summary(frame_latencies_ms: List[float], budget_ms: float = 20.0) -> Dict[str, Any]:
        """Summarizes edge latency percentiles against the Raspberry Pi 5 <= 20 ms cap."""
        if not frame_latencies_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "within_budget": True}
        arr = np.asarray(frame_latencies_ms, dtype=np.float64)
        p50, p95, p99 = [float(np.percentile(arr, q)) for q in (50, 95, 99)]
        return {
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "within_budget": bool(p95 <= budget_ms),
            "budget_ms": float(budget_ms),
        }
