import numpy as np
from typing import Dict, Any

class RunningNormaliser:
    """
    Welford online algorithm for tracking running mean and variance.
    Ensures that RL inputs stay within a stable range (approx [-5, 5]).
    """
    def __init__(self, dim: int, clip: float = 5.0):
        self.dim = dim
        self.clip = clip
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var  = np.ones(dim,  dtype=np.float64)
        self.count = 0

    def update(self, x: np.ndarray) -> None:
        """Update statistics with a new observation (or batch)."""
        # Supports both single vectors and batches
        if x.ndim == 1:
            x = x.reshape(1, -1)
        
        for i in range(x.shape[0]):
            self.count += 1
            delta = x[i] - self.mean
            self.mean += delta / self.count
            delta2 = x[i] - self.mean
            self.var += delta * delta2

    def normalise(self, x: np.ndarray) -> np.ndarray:
        """Scale x using the current mean and standard deviation."""
        std = np.sqrt(self.var / max(self.count - 1, 1)) + 1e-8
        norm_x = (x - self.mean) / std
        return np.clip(norm_x, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "var": self.var.tolist(),
            "count": self.count,
            "dim": self.dim
        }

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.mean = np.array(d["mean"])
        self.var = np.array(d["var"])
        self.count = d["count"]
        self.dim = d["dim"]
