# 04 — Environment Layer

> The asyncio↔ParallelEnv bridge (resolved), `TradingGymnasiumEnv` design, indicator warmup, normaliser state, observation/action/reward spaces, and execution phase progression.

---

## The Parallelism Paradox — Root Cause and Resolution

### What the previous design got wrong

The original design specified `threading.Queue` as the bridge between `NautilusActor` and `TradingGymnasiumEnv`. This is **incorrect** and would fail at runtime. Here is the exact contradiction:

```mermaid
graph LR
    subgraph MAIN["Main process (rl-env container)"]
        NT["NautilusTrader\nBacktestEngine / TradingNode\nevent kernel thread"]
        ACT["NautilusActor ×1500\non_bar() / on_order_filled()"]
        NT -->|"event kernel"| ACT
    end
    subgraph SUB1["Subprocess 0 (spawned by ParallelEnv)"]
        GYM0["TradingGymnasiumEnv\nagent 0\nstep() call"]
    end
    subgraph SUB2["Subprocess 1"]
        GYM1["TradingGymnasiumEnv\nagent 1"]
    end
    subgraph SUBN["Subprocess 1499"]
        GYMN["TradingGymnasiumEnv\nagent 1499"]
    end
    ACT -.->|"❌ threading.Queue\nDOES NOT CROSS\nprocess boundary"| GYM0
    ACT -.->|"❌"| GYM1
    ACT -.->|"❌"| GYMN
```

TorchRL's `ParallelEnv` uses `mp_start_method='spawn'` by default and creates a dedicated OS subprocess per environment. A `threading.Queue` only works within a single process address space — it cannot pass data across the subprocess boundary. This is a hard failure, not a performance tradeoff.

### Three candidate solutions evaluated

| Option | Mechanism | Verdict | Reason |
|--------|-----------|---------|--------|
| **A — Threaded** | Replace `ParallelEnv` with `SerialEnv` + a custom thread-pool runner | ⚠ GIL-limited | `SerialEnv` steps agents sequentially. The Python GIL means `FeatureBuilder` (numpy-heavy) cannot run truly in parallel. Throughput limited to ~1 agent at a time. Unacceptable for 1500 agents. |
| **B — `multiprocessing.Queue` × 3000** | One `mp.Queue` per agent (obs + reward) | ⚠ OS overhead | 3000 named pipes with independent OS scheduling. Each queue has kernel overhead. At 1500 agents this produces significant context-switch pressure and is fragile at scale. |
| **C — TCP Server** | Single `NautilusServer` process exposes one TCP port (e.g., 5000). `TradingGymnasiumEnv` connects on init, sends `agent_id` for identification, then follows the action/obs loop. | ✅ **Selected (POC)** | Easiest to implement across containers without shared volumes. Works on any network. Performance is sufficient for POC scale. |

---

## Selected Architecture: TCP Bridge (Option C)

```mermaid
graph TD
    subgraph MAIN["Main process — rl-env container"]
        NT["NautilusTrader engine\n(BacktestEngine or TradingNode)"]
        ACT["NautilusActor ×1500\non_bar pushes to NautilusServer"]
        SERVER["NautilusServer\nasyncio TCP server\nPort 5000\nMultiplexed by agent_id"]
        NT -->|"on_bar / on_order_filled"| ACT
        ACT -->|"obs + reward bytes via call_soon_threadsafe"| SERVER
    end

    subgraph PENV["ParallelEnv subprocesses (spawned by TorchRL)"]
        GYM0["TradingGymnasiumEnv 0\nTCPClient → rl-env:5000"]
        GYM1["TradingGymnasiumEnv 1\nTCPClient → rl-env:5000"]
        GYMN["TradingGymnasiumEnv 1499\nTCPClient → rl-env:5000"]
    end

    SERVER <-->|"send action (4B float)\nrecv obs+reward+done\nblocking per step()"| GYM0
    SERVER <-->|"TCP"| GYM1
    SERVER <-->|"TCP"| GYMN
```

### Startup and readiness sequence

```mermaid
sequenceDiagram
    participant MAIN as main.py (main process)
    participant SERVER as NautilusServer
    participant PENV as ParallelEnv (TorchRL)
    participant GYM as TradingGymnasiumEnv subprocesses

    MAIN->>SERVER: start asyncio TCP server (Port 5000)
    MAIN->>MAIN: wait for server readiness
    MAIN->>PENV: ParallelEnv(num_workers=1500, ...)
    PENV->>GYM: spawn 1500 subprocesses
    GYM->>SERVER: connect to rl-env:5000
    GYM->>SERVER: send agent_id (4B int)
    SERVER-->>GYM: connection accepted & identified
    MAIN->>PENV: collector.reset()
    Note over GYM,SERVER: All 1500 connections live for duration of training
```

### NautilusServer — asyncio TCP server (main process)

```python
# nautilus_layer/nautilus_server.py
import asyncio, struct, numpy as np

class AgentConnection:
    """One identified connection per agent — lives in the main process."""
    def __init__(self, agent_id: int, actor):
        self.agent_id = agent_id
        self.actor = actor
        self._obs_ready    = asyncio.Event()
        self._pending_obs: np.ndarray | None = None
        self._pending_reward: float = 0.0
        self._pending_done: bool = False

    def push_obs(self, obs: np.ndarray, reward: float, done: bool) -> None:
        """Called from NautilusActor.on_bar() via call_soon_threadsafe."""
        self._pending_obs    = obs
        self._pending_reward = reward
        self._pending_done   = done
        self._obs_ready.set()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            # 1. First 4 bytes identify the agent_id
            id_bytes = await reader.readexactly(4)
            agent_id = struct.unpack("i", id_bytes)[0]
            
            # (Logic to bind this handle to the correct AgentConnection instance)
            
            while True:
                # 2. Receive action from subprocess (4 bytes float32)
                action_bytes = await reader.readexactly(4)
                action = struct.unpack("f", action_bytes)[0]

                if action == -999.0:                   # reset sentinel
                    self.actor.on_episode_reset()
                else:
                    self.actor.submit_order(action)    # non-blocking

                # 3. Wait for NautilusTrader to deliver next obs + reward
                await asyncio.wait_for(self._obs_ready.wait(), timeout=65.0)
                self._obs_ready.clear()

                # 4. Send header (reward:f4, obs_len:f4, done:bool) + obs bytes
                obs_bytes = self._pending_obs.astype(np.float32).tobytes()
                header = struct.pack("ff?",
                    self._pending_reward,
                    float(len(obs_bytes)),
                    self._pending_done)
                writer.write(header + obs_bytes)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError, asyncio.TimeoutError):
            pass

async def run_nautilus_server(agents: list, host="0.0.0.0", port=5000) -> None:
    # ... setup logic ...
    server = await asyncio.start_server(handler_factory, host, port)
    await server.serve_forever()
```

### TradingGymnasiumEnv — TCP client (subprocess)

```python
# env_layer/trading_gym_env.py
import socket, struct, time
import numpy as np
import gymnasium

class TradingGymnasiumEnv(gymnasium.Env):
    def __init__(self, agent_id: int, obs_dim: int, host="rl-env", port=5000):
        super().__init__()
        self.agent_id = agent_id
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        # ... spaces ...

    def _connect(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        for _ in range(60):
            try:
                self._sock.connect((self.host, self.port))
                # Identify ourselves immediately
                self._sock.sendall(struct.pack("i", self.agent_id))
                return
            except (ConnectionRefusedError, socket.gaierror):
                time.sleep(0.5)
        raise RuntimeError(f"Could not connect to NautilusServer at {self.host}:{self.port}")
```

**Data throughput:** At 1500 agents, obs_dim=200, float32: `1.21 MB/step` over TCP. Sufficient for POC.

---

## Future Feature: High-Performance IPC Migration

While TCP is used for the POC for its ease of implementation and cross-container compatibility, production scaling may require switching to lower-overhead mechanisms:

| Mechanism | Benefits | When to migrate |
|-----------|----------|-----------------|
| **Unix Domain Sockets (UDS)** | Zero network stack overhead; bypasses kernel TCP/IP. | When CPU overhead in `rl-env` becomes the bottleneck. |
| **ZeroMQ (ipc/tcp)** | Built-in multipart messaging, automatic reconnection, and high-water mark management. | When building more complex multi-node training clusters. |
| **gRPC / Shared Memory** | Typed schemas (Protobuf) and ultra-low latency via shared memory segments. | When scaling to massive observation spaces (> 1000 dims). |

---

## Indicator warmup — `reset()` readiness guard

NautilusTrader indicators (EMA, ATR, Bollinger, RSI) require a warmup period before producing valid values. `reset()` must not return until the actor's `FeatureBuilder` reports ready.

```mermaid
sequenceDiagram
    participant GYM as TradingGymnasiumEnv.reset()
    participant SERVER as NautilusServer
    participant ACT as NautilusActor
    participant NT as NautilusTrader

    GYM->>SERVER: send sentinel -999.0 (reset)
    SERVER->>ACT: actor.on_episode_reset()
    ACT->>ACT: warmup_ready = False\nstep_count = 0
    loop Warmup bars (e.g. 55 bars for 55-EMA)
        NT->>ACT: on_bar(bar)
        ACT->>ACT: update indicators\ncheck warmup_ready
        note over ACT: No obs pushed during warmup
    end
    ACT->>ACT: warmup_ready = True
    ACT->>SERVER: push_obs(first valid obs, reward=0, done=False)
    SERVER->>GYM: send header + obs bytes
    GYM-->>GYM: return obs — episode begins
```

```python
# In NautilusActor
WARMUP_BARS = 55   # >= longest indicator lookback in FeatureBuilder

def on_bar(self, bar: Bar) -> None:
    self._step_count += 1
    self.feature_builder.update(bar)      # always update indicators

    if self._step_count < WARMUP_BARS:
        return                            # silently skip — no obs pushed

    obs = self._build_observation(bar)
    asyncio.get_event_loop().call_soon_threadsafe(
        self._conn.push_obs, obs, self._last_reward, self._done
    )
```

> **Config:** Add `env.warmup_bars: 55` to `config.yaml`. Must be >= longest indicator lookback. Smoke test sets this to `3` for speed.

---

## Observation normaliser — checkpoint consistency

The `RunningNormaliser` state **must be saved and loaded as part of the model checkpoint**. Restoring `model_weights.pth` without the normaliser state causes the live policy to receive inputs on a different scale than training — a silent correctness bug that degrades performance without crashing.

```python
# env_layer/obs_normaliser.py
import numpy as np

class RunningNormaliser:
    """Welford online algorithm. Thread-safe for reads; lock for updates."""
    def __init__(self, dim: int, clip: float = 5.0):
        self.dim = dim; self.clip = clip
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var  = np.ones(dim,  dtype=np.float64)
        self.count = 0

    def update(self, x: np.ndarray) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.var  += delta * (x - self.mean)

    def normalise(self, x: np.ndarray) -> np.ndarray:
        std = np.sqrt(self.var / max(self.count - 1, 1)) + 1e-8
        return np.clip((x - self.mean) / std, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(),
                "count": self.count, "dim": self.dim}

    def load_state_dict(self, d: dict) -> None:
        self.mean = np.array(d["mean"]); self.var = np.array(d["var"])
        self.count = d["count"]

# Checkpoint integration — torchrl_layer/trainer.py
def save_checkpoint(model, normaliser, path):
    torch.save({"model": model.state_dict(), "normaliser": normaliser.state_dict()}, path)

def load_checkpoint(model, normaliser, path):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    normaliser.load_state_dict(ckpt["normaliser"])    # ← required
```

---

## Observation space

| Component | Content | Notes |
|-----------|---------|-------|
| Market features | float32[market_dim] from `FeatureBuilder` | Pluggable. Normalised. |
| Account state | 6 fields (see below) | Normalised by `RunningNormaliser`. |
| **Total** | float32[market_dim + 6] | Clipped to [−5, 5] after normalisation. |

### Account state fields

| Field | Computation |
|-------|------------|
| `cash_fraction` | `cash / initial_cash` |
| `position` | `signed_position / max_position` |
| `avg_entry_relative` | `avg_entry_price / current_close` |
| `unrealised_pnl` | `unrealised_pnl / initial_cash` |
| `drawdown` | `(current_value − peak_value) / peak_value` |
| `episode_progress` | `step_count / max_steps` |

---

## Action space

| Mode | Space | Interpretation | When to use |
|------|-------|---------------|-------------|
| Discrete | `Discrete(3)` | 0=flat, 1=long, 2=short | Sprint 3 baseline |
| Continuous | `Box(−1, 1, shape=(1,))` | Target position fraction | Sprint 4 onwards |

**Position-change gate (rate limit mitigation):** If `|target − current_position| < 0.01`, no order is submitted. This reduces Binance order rate from potentially 1500/min to ~450–750/min.

---

## Reward function

```python
class PBRSReward(RewardFn):
    """Default: Potential-Based Reward Shaping on portfolio value."""
    def __call__(self, prev: AgentState, action: float, next: AgentState) -> float:
        phi_next = next.cash + next.unrealised_pnl
        phi_prev = prev.cash + prev.unrealised_pnl
        return phi_next - self.gamma * phi_prev
```

---

## Execution phase progression

```mermaid
stateDiagram-v2
    [*] --> Backtest : MODE=backtest
    Backtest : Backtest warm-start\nBacktestEngine\nUDS bridge active\nMax CPU speed
    Backtest --> Paper : warm-start complete\nMODE=paper
    Paper : Paper trading\nTradingNode paper account\nLive Binance data\nSimulated fills
    Paper --> Testnet : paper validated\nMODE=testnet
    Testnet : Testnet\nTradingNode testnet=True\nReal Binance testnet API
    Testnet --> Live : out of scope for POC
```

| Aspect | Backtest | Paper | Testnet |
|--------|---------|-------|---------|
| Bridge | UDS | UDS | UDS |
| Data source | `ParquetDataCatalog` | Binance WebSocket | Binance WebSocket |
| Fill execution | `BacktestEngine` fill model | Paper account (simulated) | Real Binance testnet |
| Rate limits | None | None | Binance testnet limits apply |
| `NautilusActor` code | **Identical** | **Identical** | **Identical** |
| `TradingGymnasiumEnv` code | **Identical** | **Identical** | **Identical** |

---

## ADR-001-v2 — UDS bridge replaces threading.Queue

**Status:** Accepted (supersedes original ADR-001)

**Context:** Research confirmed TorchRL's `ParallelEnv` spawns OS subprocesses via `mp_start_method='spawn'`. A `threading.Queue` does not cross process boundaries and would silently deliver no data or raise `RuntimeError` at runtime.

**Decision:** Replace `threading.Queue` with a `NautilusServer` running an `asyncio` Unix Domain Socket server in the main process. Each of the 1500 `TradingGymnasiumEnv` subprocesses holds one persistent socket connection. Actions flow subprocess→server; `(obs, reward, done)` bytes flow server→subprocess.

**Data format:** Raw `float32` bytes. No pickle. `1500 × (200×4 + 9) bytes ≈ 1.2 MB/step` — negligible over UDS.

**Consequences:**
- `NautilusServer` must start and all 1500 sockets must exist before `ParallelEnv` spawns. Add a `wait_for_sockets()` readiness check in `main.py`.
- Socket files in `/tmp/rl_sockets/`. Add `rm -rf /tmp/rl_sockets` to container `CMD` preamble for clean restarts.
- `ipc: host` is still required for TorchRL's own shared memory buffers; UDS files travel via the host `/tmp` filesystem, not `/dev/shm`.
