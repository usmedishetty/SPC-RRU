"""
Local Group Invariance (LGI) rPPG Projection Algorithm.
Based on Pilz et al., "Local Group Invariance for Heart Rate Estimation from Face Videos", CVPRW 2018.
Projects spatial RGB temporal traces into an invariant subspace orthogonal to illumination changes.
"""

import numpy as np


class LGIAlgorithm:
    """
    Local Group Invariance (LGI) projection algorithm.
    Extracts motion-invariant blood volume pulse (BVP) via SVD orthogonalization.
    """

    @staticmethod
    def extract_bvp(rgb_trace: np.ndarray) -> np.ndarray:
        """
        Extracts BVP from an RGB trace [T x 3] using Local Group Invariance.
        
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
            
        # Temporal normalization
        mean_c = np.mean(arr, axis=0, keepdims=True)
        mean_c[mean_c == 0] = 1e-6
        norm_trace = (arr / mean_c) - 1.0  # [T, 3]
        
        # SVD on spatial-temporal matrix [3, T]
        X = norm_trace.T  # [3, T]
        try:
            U, S, Vt = np.linalg.svd(X, full_matrices=False)
            # The first singular vector corresponds to dominant illumination variance
            u1 = U[:, 0:1]  # [3, 1]
            # Projection matrix onto orthogonal subspace: P = I - u1 * u1^T
            P = np.eye(3) - (u1 @ u1.T)
            # Project data: Y = P * X [3, T]
            Y = P @ X
            # BVP is taken from the second principal direction
            bvp = Y[1, :]
        except np.linalg.LinAlgError:
            # Fallback to green minus red difference
            bvp = norm_trace[:, 1] - norm_trace[:, 0]
            
        # Zero-mean normalization
        bvp = bvp - np.mean(bvp)
        std = np.std(bvp)
        if std > 1e-8:
            bvp = bvp / std
            
        return bvp
