import asyncio
import numpy as np
from typing import Optional
from nautilus_trader.common.actor import Actor
from nautilus_trader.config import ActorConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.orders import MarketOrder
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.objects import Quantity

from env_layer.feature_builder import TechnicalFeatureBuilder
from env_layer.reward_fn import SimplePnLReward, AgentState
from env_layer.obs_normaliser import RunningNormaliser

class NautilusActor(Actor):
    """
    NautilusTrader Actor that acts as the data provider and execution agent 
    for an RL policy.
    """
    def __init__(
        self, 
        symbol: str, 
        agent_id: int, 
        seed: int, 
        config: ActorConfig,
        warmup_bars: int = 55
    ):
        super().__init__(config)
        self.symbol = symbol
        self.instrument_id = InstrumentId.from_str(f"{symbol}.BINANCE")
        self.agent_id = agent_id
        self.seed = seed
        self.warmup_bars = warmup_bars
        
        self.feature_builder = TechnicalFeatureBuilder()
        self.reward_fn = SimplePnLReward()
        
        # 5 market + 6 account = 11 dims
        self.normaliser = RunningNormaliser(dim=11)
        
        # Injected by NautilusServer
        self._conn = None 
        
        # Internal state
        self._step_count = 0
        self._last_reward = 0.0
        self._done = False
        self._last_state: Optional[AgentState] = None
        self._initial_cash: float = 10000.0 # Will be updated from portfolio

    def on_start(self) -> None:
        # Subscribe to bars
        bar_type = BarType.from_str(f"{self.symbol}.BINANCE-1-MINUTE-LAST-EXTERNAL")
        self.subscribe_bars(bar_type)

    def on_bar(self, bar: Bar) -> None:
        self._step_count += 1
        
        # 1. Update indicators
        self.feature_builder.update(bar)
        
        # 2. Skip if in warmup
        if self._step_count < self.warmup_bars:
            return
        
        # 3. Capture current account state
        current_state = self._get_agent_state()
        
        # 4. Compute reward if we have a previous state
        reward = 0.0
        if self._last_state:
            # We use a dummy action of 0 for reward calculation if not triggered by order
            reward = self.reward_fn(self._last_state, 0.0, current_state)
        
        self._last_state = current_state
        
        # 5. Build observation vector
        market_features = self.feature_builder.compute()
        account_features = self._build_account_vector(current_state)
        raw_obs = np.concatenate([market_features, account_features])
        
        # 6. Normalise
        self.normaliser.update(raw_obs)
        obs = self.normaliser.normalise(raw_obs)
        
        # 7. Push to UDS/TCP connection via asyncio loop
        if self._conn:
            asyncio.get_event_loop().call_soon_threadsafe(
                self._conn.push_obs, obs, reward, self._done
            )

    def on_order_filled(self, event: OrderFilled) -> None:
        # We could also trigger reward pushes on order fills if needed, 
        # but standard RL steps on every bar.
        pass

    def submit_order(self, action: float) -> None:
        """
        Translates RL action to NautilusTrader order with position gating.
        Discrete(3): 0=flat, 1=long, 2=short
        Continuous: float in [-1, 1]
        """
        if self.portfolio is None:
            self.log.warning(f"Agent {self.agent_id} portfolio is None, skipping order.")
            return

        # 1. Map action to target position fraction
        if self.config.component_id.startswith("ACTOR"): # Assuming discrete for POC
            target = {0: 0.0, 1: 1.0, 2: -1.0}[int(action)]
        else:
            target = float(np.clip(action, -1, 1))

        # 2. Get current position from portfolio
        current_pos = float(self.portfolio.position(self.instrument_id).signed_quantity)
        
        # 3. Position-change gating: only submit order if delta is meaningful
        # Primary Binance rate-limit mitigation strategy (Task 4.2)
        delta = target - current_pos
        if abs(delta) < 0.01:
            return # Skip submission to save rate limit quota

        # 4. Construct and submit MarketOrder
        side = OrderSide.BUY if delta > 0 else OrderSide.SELL
        qty = abs(delta) * self._max_position_qty
        
        order = MarketOrder(
            trader_id=self.trader_id,
            strategy_id=self.strategy_id,
            instrument_id=self.instrument_id,
            client_order_id=self.cache.next_client_order_id(),
            order_side=side,
            quantity=Quantity.from_str(str(qty)),
            time_in_force=TimeInForce.IOC,
        )
        
        self.submit_order(order)
        self.log.info(f"Agent {self.agent_id} submitted {side} order for {qty} {self.symbol}")

    def on_episode_reset(self) -> None:
        """Called when Gym sends reset sentinel."""
        self._step_count = 0
        self._last_state = None
        self._done = False
        self.log.info(f"Agent {self.agent_id} resetting for new episode.")

    def _get_agent_state(self) -> AgentState:
        # Pull real data from self.portfolio and self.cache
        if self.portfolio is None:
            return AgentState(
                cash=10000.0,
                position=0.0,
                unrealised_pnl=0.0,
                realised_pnl=0.0,
                drawdown=0.0,
                step=self._step_count
            )
            
        return AgentState(
            cash=float(self.portfolio.account(self.instrument_id.venue).free_margin),
            position=float(self.portfolio.position(self.instrument_id).signed_quantity),
            unrealised_pnl=float(self.portfolio.unrealised_pnl(self.instrument_id)),
            realised_pnl=float(self.portfolio.realised_pnl(self.instrument_id)),
            drawdown=0.0, # Calculate from portfolio
            step=self._step_count
        )

    def _build_account_vector(self, state: AgentState) -> np.ndarray:
        # 6 account fields as defined in docs
        return np.array([
            state.cash / 10000.0,
            state.position,
            0.0, # avg entry relative
            state.unrealised_pnl / 10000.0,
            state.drawdown,
            state.step / 1440.0
        ], dtype=np.float32)
