# 03 — NautilusTrader Layer

> Threading model, swarm topology, BacktestEngine and TradingNode configuration, actor lifecycle.

---

## Overview

NautilusTrader is a Rust-native event-driven engine. Its Rust core provides a single-threaded, deterministic event kernel. Background services (WebSocket adapters, persistence, message bus) run on a multi-threaded Tokio runtime and deliver events to the kernel via channels.

The key property for this platform: **the same `NautilusActor` code runs identically in `BacktestEngine` and `TradingNode`.** There is no separate backtesting codebase.

---

## Threading model

```mermaid
graph TD
    subgraph TOKIO["Tokio async runtime (background threads)"]
        WS["Binance WebSocket adapter\nkline stream consumer"]
        PERSIST["Persistence layer\nRedis / in-memory cache"]
        MSGBUS["Message bus\ninter-component delivery"]
    end
    subgraph KERNEL["NautilusTrader event kernel (single thread)"]
        DE["DataEngine\nbar aggregation"]
        RE["RiskEngine\nposition limits / drawdown"]
        PORT["Portfolio\nPnL / cash / margin"]
        ACTORS["NautilusActor callbacks\non_bar · on_order_filled\non_position_changed"]
    end
    WS -->|"channel: bar close event"| DE
    DE -->|"on_bar dispatch"| ACTORS
    ACTORS -->|"submit_order()"| RE
    RE -->|"validated order"| PORT
    PORT -->|"account state update"| ACTORS
```

> **Critical constraint for the bridge:** All `NautilusActor` callbacks — `on_bar`, `on_order_filled`, `on_position_changed` — run on the NautilusTrader event kernel thread inside the **main process**. They must return as fast as possible. Any blocking call stalls the entire kernel and causes missed fills, late order submissions, and stale observations.
>
> **Key architectural fact confirmed by research:** <cite>TorchRL's `ParallelEnv` spawns dedicated subprocesses — one per environment — using `mp_start_method='spawn'` by default.</cite> This means `TradingGymnasiumEnv.step()` executes in a **different OS process** from the `NautilusActor`, not just a different thread. A `threading.Queue` only works within one process. The bridge must therefore use cross-process IPC. See §04 (ADR-001-v2) for the selected solution: a **batched Unix Domain Socket server** (Option C from the audit).

---

## Swarm topology: 50 symbols × 30 seeds

```mermaid
graph TD
    BUILDER["SwarmBuilder\nbuilds 50×30 grid"]

    subgraph G1["Group 0 — BTCUSDT-PERP"]
        A0_0["Agent(symbol=0, seed=0)"]
        A0_1["Agent(symbol=0, seed=1)"]
        A0_N["... Agent(symbol=0, seed=29)"]
    end
    subgraph G2["Group 1 — ETHUSDT-PERP"]
        A1_0["Agent(symbol=1, seed=0)"]
        A1_N["... Agent(symbol=1, seed=29)"]
    end
    subgraph GN["Group 49 — SYMBOL49-PERP"]
        AN_0["Agent(symbol=49, seed=0)"]
        AN_N["... Agent(symbol=49, seed=29)"]
    end

    BUILDER --> G1
    BUILDER --> G2
    BUILDER --> GN

    NODE["Single TradingNode\n(live mode)\nor BacktestEngine per worker\n(backtest mode)"]
    G1 --> NODE
    G2 --> NODE
    GN --> NODE
```

The two dimensions encode two different kinds of diversity:

| Dimension | What varies | Why |
|-----------|------------|-----|
| **Symbol group** (50) | Market regime, volatility, liquidity | Cross-asset diversity. Agents in different groups see fundamentally different price dynamics. |
| **Seed within group** (30) | Random initialisation, exploration noise | Intra-group diversity. All 30 agents trade the same symbol with the same hyperparameters. Seed variance is used for ensemble averaging and training stability estimation. |

---

## `SwarmBuilder` — agent grid construction

```python
# nautilus_layer/swarm_builder.py
from itertools import product
from nautilus_trader.model.identifiers import TraderId

def build_swarm(engine, symbols: list[str], n_seeds: int) -> list[NautilusActor]:
    actors = []
    for symbol_id, symbol in enumerate(symbols):
        for seed in range(n_seeds):
            actor = NautilusActor(
                symbol=symbol,
                symbol_id=symbol_id,
                seed=seed,
                config=ActorConfig(
                    component_id=f"ACTOR-{symbol_id:03d}-{seed:03d}"
                ),
            )
            engine.add_actor(actor)
            actors.append(actor)
    return actors
```

---

## `NautilusActor` — full lifecycle

```mermaid
stateDiagram-v2
    [*] --> PRE_INITIALIZED
    PRE_INITIALIZED --> INITIALIZED : engine.add_actor()
    INITIALIZED --> STARTING : engine.run() / node.start()
    STARTING --> RUNNING : on_start() — subscribe_bars()
    RUNNING --> RUNNING : on_bar() — push to obs_queue\non_order_filled() — push to reward_queue\non_position_changed() — update account state
    RUNNING --> STOPPING : engine completes / node.stop()
    STOPPING --> STOPPED : on_stop() — unsubscribe, flush queues
    STOPPED --> [*]
```

```python
# nautilus_layer/actor.py
import queue
from nautilus_trader.common.actor import Actor
from nautilus_trader.config import ActorConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.events import OrderFilled

class NautilusActor(Actor):
    def __init__(self, symbol: str, symbol_id: int, seed: int, config: ActorConfig):
        super().__init__(config)
        self.symbol = symbol
        self.symbol_id = symbol_id
        self.seed = seed

        # Thread-safe queues — bridge to TradingGymnasiumEnv (different thread)
        self._obs_q: queue.Queue    = queue.Queue(maxsize=4)
        self._reward_q: queue.Queue = queue.Queue(maxsize=4)

        # Per-agent account state (updated on each event)
        self._cash: float           = 0.0
        self._position: float       = 0.0
        self._avg_entry: float      = 0.0
        self._unrealised_pnl: float = 0.0
        self._episode_step: int     = 0
        self._peak_value: float     = 0.0

    def on_start(self) -> None:
        # Called on the NautilusTrader event kernel thread
        self.subscribe_bars(self.bar_type)

    def on_bar(self, bar: Bar) -> None:
        # Called on the event kernel thread — must return immediately
        obs = self._build_observation(bar)
        try:
            self._obs_q.put_nowait(obs)   # non-blocking; raises queue.Full if backed up
        except queue.Full:
            # Log backlog warning; env is falling behind bar cadence
            self.log.warning(f"obs_queue full for agent {self.symbol_id}:{self.seed}")

    def on_order_filled(self, event: OrderFilled) -> None:
        # Called on the event kernel thread
        self._update_account_state(event)
        reward = self._compute_reward()
        try:
            self._reward_q.put_nowait(reward)
        except queue.Full:
            self.log.warning(f"reward_queue full for agent {self.symbol_id}:{self.seed}")

    def submit_order(self, action: float | int) -> None:
        # Called from TradingGymnasiumEnv.step() — a different thread
        # NautilusTrader's submit_order() is thread-safe
        order = self._action_to_order(action)
        if order is not None:
            self.submit_order(order)

    def _build_observation(self, bar: Bar) -> np.ndarray:
        market_features = self.feature_builder.compute(bar)
        account_state = np.array([
            self._cash / self._initial_cash,     # cash fraction ∈ [0, 1]
            np.clip(self._position, -1, 1),       # position ∈ [−1, 1]
            self._avg_entry / bar.close,          # avg entry relative to close
            np.clip(self._unrealised_pnl / self._initial_cash, -1, 1),
            self._drawdown(),
            self._episode_step / self._max_steps, # episode progress ∈ [0, 1]
        ], dtype=np.float32)
        return np.concatenate([market_features, account_state])

    def _drawdown(self) -> float:
        current_value = self._cash + self._unrealised_pnl
        self._peak_value = max(self._peak_value, current_value)
        if self._peak_value == 0:
            return 0.0
        return np.clip((current_value - self._peak_value) / self._peak_value, -1, 0)
```

---

## BacktestEngine configuration (warm-start)

```python
# nautilus_layer/backtest_runner.py
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.enums import OmsType, AccountType

def build_backtest_engine(config: dict) -> BacktestEngine:
    engine = BacktestEngine(config=BacktestEngineConfig(
        trader_id=TraderId("TRAINER-BACKTEST-001"),
    ))

    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.HEDGING,           # required for USDT futures
        account_type=AccountType.MARGIN,
        base_currency=None,                  # multi-currency
        starting_balances=[Money(10_000, USDT)],
        fill_model=FillModel(
            prob_fill_on_limit=1.0,
            prob_fill_on_stop=1.0,
            prob_slippage=0.0,               # no slippage in warm-start
        ),
    )

    # Add all 50 instruments
    for instrument in load_instruments(config["binance"]["symbols"]):
        engine.add_instrument(instrument)

    # Load historical bars from catalog
    catalog = ParquetDataCatalog(config["data"]["catalog_path"])
    for symbol in config["binance"]["symbols"]:
        bars = catalog.bars([BarType.from_str(f"{symbol}-1-MINUTE-LAST-EXTERNAL")])
        engine.add_data(bars)

    # Build and register 1500 actors
    actors = build_swarm(
        engine=engine,
        symbols=config["binance"]["symbols"],
        n_seeds=config["swarm"]["seeds_per_symbol"],
    )

    return engine, actors
```

---

## TradingNode configuration (paper / testnet)

```python
# nautilus_layer/live_runner.py
from nautilus_trader.live.node import TradingNode, TradingNodeConfig
from nautilus_trader.adapters.binance.config import (
    BinanceDataClientConfig,
    BinanceExecClientConfig,
)
from nautilus_trader.adapters.binance.common.enums import BinanceAccountType

def build_trading_node(config: dict, actors: list[NautilusActor]) -> TradingNode:
    mode = config["mode"]
    is_testnet = (mode == "testnet")

    node = TradingNode(config=TradingNodeConfig(
        trader_id=TraderId("TRAINER-LIVE-001"),
        data_clients={
            "BINANCE": BinanceDataClientConfig(
                api_key=os.environ["BINANCE_API_KEY"],
                api_secret=os.environ["BINANCE_API_SECRET"],
                account_type=BinanceAccountType.USDT_FUTURE,
                testnet=is_testnet,
            )
        },
        exec_clients={
            "BINANCE": BinanceExecClientConfig(
                api_key=os.environ["BINANCE_API_KEY"],
                api_secret=os.environ["BINANCE_API_SECRET"],
                account_type=BinanceAccountType.USDT_FUTURE,
                testnet=is_testnet,
            )
        },
        risk_engine=LiveRiskEngineConfig(
            # Binance USDT Futures: 300 orders per 10 seconds = 1800/min
            # We set 250/10s to leave headroom
            max_order_submit_rate="250/00:00:10",
            max_notional_per_order=Decimal("500"),
        ),
        cache=CacheConfig(
            database=DatabaseConfig(
                type="redis",
                host="redis",
                port=6379,
            ) if config.get("use_redis") else None,
            buffer_interval_ms=100,
        ),
    ))

    # Register all 1500 actors
    for actor in actors:
        node.add_actor(actor)

    return node
```

---

## Mode-switching sequence

```mermaid
sequenceDiagram
    participant OPS as Operator
    participant COMPOSE as Podman Compose
    participant ENV as rl-env
    participant TRAINER as rl-trainer

    Note over OPS,TRAINER: Phase 1 — Backtest warm-start
    OPS->>COMPOSE: MODE=backtest podman-compose up
    COMPOSE->>ENV: start rl-env (BacktestEngine)
    COMPOSE->>TRAINER: start rl-trainer
    ENV->>TRAINER: rollouts from fast backtest replay
    TRAINER->>TRAINER: PPO training at CPU replay speed
    TRAINER-->>ENV: broadcast updated theta
    TRAINER->>TRAINER: save model_weights.pth at 600s intervals

    Note over OPS,TRAINER: Phase 2 — Paper trading (no real orders)
    OPS->>COMPOSE: MODE=paper podman-compose up --force-recreate rl-env rl-trainer
    ENV->>ENV: switch to TradingNode, paper account
    ENV->>TRAINER: live rollouts (1500 tuples/bar close)
    TRAINER->>TRAINER: continue PPO, load warm weights

    Note over OPS,TRAINER: Phase 3 — Testnet
    OPS->>COMPOSE: MODE=testnet podman-compose up --force-recreate rl-env rl-trainer
    ENV->>ENV: TradingNode, testnet=True, real order submission
```
