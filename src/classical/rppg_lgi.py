"""Local Group Invariance (LGI) rPPG projection (Pilz et al., CVPRW 2018)."""

import numpy as np


class LGIAlgorithm:
    """LGI subspace projection via SVD."""

    @staticmethod
    def extract_bvp(rgb_trace: np.ndarray) -> np.ndarray:
        """Extract normalized 1D BVP waveform from `[T, 3]` RGB traces."""
        arr = np.asarray(rgb_trace, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        
        if arr.shape[0] == 3 and arr.shape[1] != 3:
            arr = arr.T
            
        T = arr.shape[0]
        if T < 6:
            return np.zeros(T, dtype=np.float64)
            
        mean_c = np.mean(arr, axis=0, keepdims=True)
        mean_c[mean_c == 0] = 1e-6
        norm_trace = (arr / mean_c) - 1.0
        
        X = norm_trace.T
        try:
            U, S, Vt = np.linalg.svd(X, full_matrices=False)
            u1 = U[:, 0:1]
            P = np.eye(3) - (u1 @ u1.T)
            Y = P @ X
            bvp = Y[1, :]
        except np.linalg.LinAlgError:
            bvp = norm_trace[:, 1] - norm_trace[:, 0]
            
        bvp = bvp - np.mean(bvp)
        std = np.std(bvp)
        if std > 1e-8:
            bvp = bvp / std
            
        return bvp
