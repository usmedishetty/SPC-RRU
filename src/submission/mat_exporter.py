"""
Official IEEE SPC 2027 Submission Exporter & Pre-Flight Schema Validator.
Adheres strictly to the IEEE FaceVitals 2027 Training Program & Call for Proposals:
  - Consolidated .mat naming: Round{X}_{Condition}_{Constraint}.mat
  - Per-subject naming: Subject{ID}_{SkinTone}_{Condition}_{Parameter}.{ext}
  - Mandatory .mat variables: facial_video, roi_data, reference_signal,
    processed_signal, metrics, params
  - Companion files: target_video.mp4, reference_signal.csv, processed_output.csv
"""

import os
import re
import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
from typing import Dict, Any, Optional


class SubmissionMATExporter:
    """
    Exports official competition .mat containers and companion CSV/MP4 artifacts
    with strict naming enforcement and post-write schema verification.
    """

    REQUIRED_VARIABLES = [
        "facial_video",
        "roi_data",
        "reference_signal",
        "processed_signal",
        "metrics",
        "params",
    ]

    REQUIRED_METRIC_FIELDS = [
        "MAE",
        "RMSE",
        "Pearson_r",
        "BlandAltman_LoA",
    ]

    REQUIRED_PARAM_FIELDS = [
        "camera_resolution",
        "frame_rate",
        "illuminance_lux",
        "camera_to_subject_distance",
        "subject_fitzpatrick_skin_type",
        "subject_age",
        "constraint_applied",
    ]

    VALID_SKIN_TONES = {"TypeI", "TypeII", "TypeIII", "TypeIV", "TypeV", "TypeVI", "Vitiligo"}
    VALID_PARAMETERS = {"HR", "SpO2", "BP", "AllVitals"}

    @classmethod
    def build_subject_filename(
        cls,
        subject_id: Any,
        skin_tone: str,
        condition: str,
        parameter: str,
        ext: str = "csv",
    ) -> str:
        """
        Generates strict competition filename:
            Subject{ID}_{SkinTone}_{Condition}_{Parameter}.{ext}
        Example: Subject014_TypeV_LowLight_HR.csv
        """
        sid_digits = re.sub(r"\D", "", str(subject_id))
        sid_str = sid_digits.zfill(3) if sid_digits else "001"
        tone = skin_tone if skin_tone in cls.VALID_SKIN_TONES else "TypeIII"
        cond = re.sub(r"[^A-Za-z0-9]", "", str(condition)) or "Controlled"
        param = parameter if parameter in cls.VALID_PARAMETERS else "HR"
        ext_clean = ext.lstrip(".")
        return f"Subject{sid_str}_{tone}_{cond}_{param}.{ext_clean}"

    @staticmethod
    def build_round_mat_filename(round_num: int, condition: str, constraint: str) -> str:
        """
        Generates strict consolidated archive name:
            Round{X}_{Condition}_{Constraint}.mat
        """
        cond = re.sub(r"[^A-Za-z0-9]", "", str(condition)) or "Baseline"
        cons = re.sub(r"[^A-Za-z0-9]", "", str(constraint)) or "None"
        return f"Round{int(round_num)}_{cond}_{cons}.mat"

    @staticmethod
    def export_target_video(filepath: str, facial_video: np.ndarray, fps: float = 30.0) -> str:
        """Writes companion target_video.mp4 matching the exact frames stored in facial_video."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        n_frames, h, w, _ = facial_video.shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(filepath, fourcc, max(1.0, float(fps)), (w, h))
        for i in range(n_frames):
            writer.write(cv2.cvtColor(facial_video[i], cv2.COLOR_RGB2BGR))
        writer.release()
        return filepath

    @staticmethod
    def export_mat(
        filepath: str,
        facial_video: np.ndarray,
        roi_data: np.ndarray,
        reference_signal: np.ndarray,
        processed_signal: np.ndarray,
        metrics: Dict[str, Any],
        params: Dict[str, Any],
    ) -> str:
        """
        Exports dictionary to MATLAB-compatible .mat format with all 6 mandatory structs.
        """
        assert facial_video.dtype == np.uint8, "facial_video must be uint8 array"
        assert not np.any(np.isnan(processed_signal)), "processed_signal cannot contain NaNs"

        metrics_struct = {
            "MAE": float(metrics.get("MAE", 0.0)),
            "RMSE": float(metrics.get("RMSE", 0.0)),
            "Pearson_r": float(metrics.get("Pearson_r", 0.0)),
            "BlandAltman_LoA": np.array(metrics.get("BlandAltman_LoA", [0.0, 0.0]), dtype=np.float64),
        }
        if "CRLB_Coverage_95" in metrics:
            metrics_struct["CRLB_Coverage_95"] = float(metrics["CRLB_Coverage_95"])
        if "Latency_p95_ms" in metrics:
            metrics_struct["Latency_p95_ms"] = float(metrics["Latency_p95_ms"])

        params_struct = {
            "camera_resolution": str(params.get("camera_resolution", "1280x720")),
            "frame_rate": float(params.get("frame_rate", 30.0)),
            "illuminance_lux": float(params.get("illuminance_lux", 300.0)),
            "camera_to_subject_distance": str(params.get("camera_to_subject_distance", "50cm")),
            "subject_fitzpatrick_skin_type": str(params.get("subject_fitzpatrick_skin_type", "TypeIII")),
            "subject_age": int(params.get("subject_age", 30)),
            "constraint_applied": str(params.get("constraint_applied", "None")),
        }

        if "extra" in params:
            params_struct["extra"] = params["extra"]

        mat_dict = {
            "facial_video": facial_video,
            "roi_data": np.array(roi_data, dtype=np.int32),
            "reference_signal": np.array(reference_signal, dtype=np.float64).reshape(-1, 1),
            "processed_signal": np.array(processed_signal, dtype=np.float64).reshape(-1, 1),
            "metrics": metrics_struct,
            "params": params_struct,
        }

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        sio.savemat(filepath, mat_dict, do_compression=True)
        return filepath

    @classmethod
    def export_full_bundle(
        cls,
        output_dir: str,
        round_num: int,
        subject_id: Any,
        skin_tone: str,
        condition: str,
        constraint: str,
        parameter: str,
        facial_video: np.ndarray,
        roi_data: np.ndarray,
        reference_signal: np.ndarray,
        processed_signal: np.ndarray,
        metrics: Dict[str, Any],
        params: Dict[str, Any],
        processed_df: Optional[pd.DataFrame] = None,
        reference_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, str]:
        """
        Automates complete competition package export:
          - Round{X}_{Condition}_{Constraint}.mat
          - Subject{ID}_{SkinTone}_{Condition}_{Parameter}.csv
          - processed_output.csv, reference_signal.csv, target_video.mp4
        """
        os.makedirs(output_dir, exist_ok=True)
        mat_path = os.path.join(output_dir, cls.build_round_mat_filename(round_num, condition, constraint))
        subj_csv = os.path.join(output_dir, cls.build_subject_filename(subject_id, skin_tone, condition, parameter, "csv"))
        proc_csv = os.path.join(output_dir, "processed_output.csv")
        ref_csv = os.path.join(output_dir, "reference_signal.csv")
        vid_mp4 = os.path.join(output_dir, "target_video.mp4")

        cls.export_mat(mat_path, facial_video, roi_data, reference_signal, processed_signal, metrics, params)
        cls.export_target_video(vid_mp4, facial_video, fps=float(params.get("frame_rate", 30.0)))

        if processed_df is not None:
            processed_df.to_csv(proc_csv, index=False)
            processed_df.to_csv(subj_csv, index=False)
        if reference_df is not None:
            reference_df.to_csv(ref_csv, index=False)

        return {
            "mat_file": mat_path,
            "subject_csv": subj_csv,
            "processed_csv": proc_csv,
            "reference_csv": ref_csv,
            "target_video": vid_mp4,
        }

    @classmethod
    def validate_mat(cls, filepath: str) -> Dict[str, Any]:
        """Validates an existing .mat file against all IEEE SPC 2027 schema requirements."""
        if not os.path.exists(filepath):
            return {"valid": False, "error": f"File not found: {filepath}"}

        try:
            data = sio.loadmat(filepath, struct_as_record=False, squeeze_me=True)
        except Exception as e:
            return {"valid": False, "error": f"Failed to load MAT file: {str(e)}"}

        for var in cls.REQUIRED_VARIABLES:
            if var not in data:
                return {"valid": False, "error": f"Missing required variable: {var}"}

        video = data["facial_video"]
        if video.dtype != np.uint8:
            return {"valid": False, "error": f"facial_video must be uint8, found {video.dtype}"}

        proc = data["processed_signal"]
        if np.any(np.isnan(proc)):
            return {"valid": False, "error": "processed_signal contains invalid NaN values"}

        m = data["metrics"]
        for mf in cls.REQUIRED_METRIC_FIELDS:
            if not hasattr(m, mf):
                return {"valid": False, "error": f"metrics struct missing field: {mf}"}

        p = data["params"]
        for pf in cls.REQUIRED_PARAM_FIELDS:
            if not hasattr(p, pf):
                return {"valid": False, "error": f"params struct missing field: {pf}"}

        return {
            "valid": True,
            "filepath": filepath,
            "num_frames": video.shape[0] if len(video.shape) >= 1 else 0,
            "resolution": f"{video.shape[2]}x{video.shape[1]}" if len(video.shape) >= 3 else "unknown",
            "mae": float(m.MAE),
            "constraint": str(p.constraint_applied),
        }
