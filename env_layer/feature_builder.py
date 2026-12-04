from abc import ABC, abstractmethod
import numpy as np
from nautilus_trader.model.data import Bar

class FeatureBuilder(ABC):
    """
    Abstract base class for converting market data into feature vectors.
    """
    @abstractmethod
    def update(self, bar: Bar) -> None:
        """Update internal indicator state with a new closed bar."""
        pass

    @abstractmethod
    def compute(self) -> np.ndarray:
        """Return the current feature vector."""
        pass

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """Number of features returned by compute()."""
        pass

from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex, AverageTrueRange

class TechnicalFeatureBuilder(FeatureBuilder):
    """
    Robust feature builder using NautilusTrader technical indicators.
    """
    def __init__(self):
        self.ema_fast = ExponentialMovingAverage(8)
        self.ema_mid  = ExponentialMovingAverage(21)
        self.ema_slow = ExponentialMovingAverage(55)
        self.rsi      = RelativeStrengthIndex(14)
        self.atr      = AverageTrueRange(14)
        
        self._last_close = 0.0

    def update(self, bar: Bar) -> None:
        self.ema_fast.handle_bar(bar)
        self.ema_mid.handle_bar(bar)
        self.ema_slow.handle_bar(bar)
        self.rsi.handle_bar(bar)
        self.atr.handle_bar(bar)
        self._last_close = float(bar.close)

    def compute(self) -> np.ndarray:
        # Features normalized relative to ATR or bounded (RSI)
        if not self.ema_slow.initialized:
            return np.zeros(self.feature_dim, dtype=np.float32)
            
        atr_val = float(self.atr.value) if self.atr.initialized else 1.0
        
        return np.array([
            (float(self.ema_fast.value) - self._last_close) / atr_val,
            (float(self.ema_mid.value) - self._last_close) / atr_val,
            (float(self.ema_slow.value) - self._last_close) / atr_val,
            float(self.rsi.value) / 100.0,
            atr_val / self._last_close # Volatility relative to price
        ], dtype=np.float32)

    @property
    def feature_dim(self) -> int:
        return 5
