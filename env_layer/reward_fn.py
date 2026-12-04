from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass
class AgentState:
    cash: float
    position: float
    unrealised_pnl: float
    realised_pnl: float
    drawdown: float
    step: int

class RewardFn(ABC):
    """
    Abstract base class for reward functions.
    """
    @abstractmethod
    def __call__(
        self,
        prev_state: AgentState,
        action: float,
        next_state: AgentState,
    ) -> float:
        pass

class SimplePnLReward(RewardFn):
    """
    A minimal reward function based on step change in portfolio value.
    """
    def __call__(self, prev: AgentState, action: float, next: AgentState) -> float:
        prev_value = prev.cash + prev.unrealised_pnl
        next_value = next.cash + next.unrealised_pnl
        return next_value - prev_value
