"""
Blood Volume Pulse Vector (PBV) rPPG Projection Algorithm.
Based on De Haan & Van Leest, "Improved motion robustness of remote-PPG by using the blood volume pulse signature",
Physiological Measurement 35(9), 1913 (2014).
"""

import numpy as np


class PBVAlgorithm:
    """
    Blood Volume Pulse Vector (PBV) projection algorithm.
    Calculates weights W = (C * C^T)^(-1) * P_bv to maximize pulsatile blood signal extraction.
    """

    @staticmethod
    def extract_bvp(rgb_trace: np.ndarray) -> np.ndarray:
        """
        Extracts BVP from an RGB trace [T x 3] using the PBV signature.
        
        Args:
            rgb_trace: Temporal array of mean RGB values of shape [T, 3] or [3, T].
            
        Returns:
            1D array of extracted BVP waveform of length T.
        """
        arr = np.asarray(rgb_trace, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        
        if arr.shape[0] == 3 and arr.shape[1] != 3:
            arr = arr.T  # Shape [T, 3]
            
        T = arr.shape[0]
        if T < 6:
            return np.zeros(T, dtype=np.float64)
            
        # Zero-mean normalized channels: C_n(t) = C(t) / mean(C)
        mean_c = np.mean(arr, axis=0, keepdims=True)
        mean_c[mean_c == 0] = 1e-6
        Cn = arr / mean_c  # [T, 3]
        
        # Empirical blood volume pulse signature vector in visible RGB
        # Derived from standard hemoglobin spectral absorption profile
        std_r = np.std(Cn[:, 0])
        std_g = np.std(Cn[:, 1])
        std_b = np.std(Cn[:, 2])
        norm_factor = np.sqrt(std_r**2 + std_g**2 + std_b**2) + 1e-8
        
        # PBV direction vector
        P_bv = np.array([std_r, std_g, std_b]) / norm_factor  # [3]
        
        # Covariance matrix Q = (C_n^T * C_n) / T
        C = Cn.T  # [3, T]
        Q = (C @ C.T) / float(T) + 1e-5 * np.eye(3)
        
        try:
            # Solve Q * W = P_bv
            W = np.linalg.solve(Q, P_bv)  # [3]
            # BVP = W^T * C / (P_bv^T * W)
            denom = float(P_bv @ W) + 1e-8
            bvp = (W @ C) / denom  # [T]
        except np.linalg.LinAlgError:
            # Fallback to green channel detrended
            bvp = Cn[:, 1] - np.mean(Cn[:, 1])
            
        bvp = bvp - np.mean(bvp)
        std = np.std(bvp)
        if std > 1e-8:
            bvp = bvp / std
            
        return bvp
