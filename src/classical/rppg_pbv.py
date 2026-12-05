"""Blood Volume Pulse Vector (PBV) projection (de Haan & Van Leest, 2014)."""

import numpy as np


class PBVAlgorithm:
    """PBV linear projection onto empirical pulse signature."""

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
        Cn = arr / mean_c
        
        std_r = np.std(Cn[:, 0])
        std_g = np.std(Cn[:, 1])
        std_b = np.std(Cn[:, 2])
        norm_factor = np.sqrt(std_r**2 + std_g**2 + std_b**2) + 1e-8
        
        P_bv = np.array([std_r, std_g, std_b]) / norm_factor
        
        C = Cn.T
        Q = (C @ C.T) / float(T) + 1e-5 * np.eye(3)
        
        try:
            W = np.linalg.solve(Q, P_bv)
            denom = float(P_bv @ W) + 1e-8
            bvp = (W @ C) / denom
        except np.linalg.LinAlgError:
            bvp = Cn[:, 1] - np.mean(Cn[:, 1])
            
        bvp = bvp - np.mean(bvp)
        std = np.std(bvp)
        if std > 1e-8:
            bvp = bvp / std
            
        return bvp
