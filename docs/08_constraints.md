# 08 — Constraints, Known Issues & Decision Log

> All hard constraints, pinned dependencies, architectural decisions with rationale, and known risks.

---

## Hard constraints

| # | Constraint | Severity | Detail |
|---|-----------|----------|--------|
| 1 | **Gymnasium pin** | 🔴 Hard — breaks data integrity | Pin `gymnasium==0.29.1`. Gymnasium 1.0 auto-reset corrupts `ParallelEnv` step counting and produces trajectory overlap. TorchRL does not support Gymnasium ≥ 1.0. |
| 2 | **NautilusTrader pin** | 🔴 Hard — breaking changes | Pin to a specific release (e.g. `1.219.0`). Do not upgrade during an active training run. |
| 3 | **ROCm device string** | 🔴 Hard — silent runtime error | Always `torch.device("cuda")`. `"hip"` and `"rocm"` raise `RuntimeError`. |
| 4 | **`ipc: host` in Podman** | 🔴 Hard — multiprocessing fails | Both `rl-env` and `rl-trainer` require `ipc: host`. PyTorch `ParallelEnv` needs POSIX shared memory; Podman's default isolated IPC namespace may have insufficient `/dev/shm`. |
| 5 | **Single TradingNode** | 🔴 Hard — architectural limit | Multiple `TradingNode` instances in one process not supported. All 1500 actors share one node. |
| 6 | **`threading.Queue` INVALID for bridge** | 🔴 Hard — silent data loss | `threading.Queue` does NOT cross OS process boundaries. `ParallelEnv` spawns subprocesses. Bridge MUST use TCP sockets (`NautilusServer`). See ADR-001-v2 in §04. |
| 7 | **`pids_limit` in Podman** | 🔴 Hard — container killed | 1500 `ParallelEnv` subprocesses × ~10 threads = ~15,000 PIDs. Set `pids_limit: 20000` on both compute containers. |
| 8 | **`ulimit nofile`** | 🔴 Hard — socket exhaustion | 1500 TCP sockets = 1500+ open file descriptors. Set `ulimits.nofile.soft: 65536`. Default Linux limit is 1024. |
| 9 | **Normaliser state in checkpoint** | 🔴 Hard — silent correctness bug | `RunningNormaliser` state MUST be saved/loaded with `model_weights.pth`. Restoring model without normaliser state = wrongly-scaled inputs in live inference. Silent, not a crash. |
| 10 | **PPO must be synchronous** | 🔴 Hard — training instability | Collector MUST pause during learner updates. Concurrent collection + learning without buffer flush = stale PPO = unstable training. Want async? Switch to SAC/TD3. |
| 11 | **Indicator warmup period** | 🟡 Operational | `NautilusActor` must not push observations until `warmup_bars` processed. NaN observations corrupt GAE. Set `env.warmup_bars` ≥ longest indicator lookback. |
| 12 | **TF32 not on ROCm** | 🟡 Informational | TF32 is CUDA-only. Not available on ROCm. Train in `float32`. |
| 13 | **Binance order rate limit** | 🟡 Operational | 1200 orders/minute. Apply position-change gating (`|Δpos| < 0.01 → skip`). Paper mode has no limit. |
| 14 | **MLflow SQLite at scale** | 🟡 Operational | SQLite cannot handle concurrent writes from 1500 child runs. Switch to PostgreSQL before Sprint 4. See §06. |
| 15 | **W&B regional availability** | 🟢 Known risk | Restricted in some regions since September 2025. MLflow is primary backend. |
| 16 | **Testing Scale Constraint** | 🟡 Operational | Sprints 1-3 MUST use a 4-agent "Mini-Swarm" (2 symbols × 2 seeds). Do not scale to 1500 until Sprint 4. |
| 17 | **Binance API Credentials** | 🔴 Hard | `BINANCE_API_KEY` and `BINANCE_API_SECRET` must be set in the environment or `.env` file for Paper/Testnet modes. Connection will fail otherwise. |

---

## Pinned dependencies

| Package | Pinned version | Notes |
|---------|---------------|-------|
| `nautilus_trader` | `1.219.0` (or latest stable at project start) | Pin to exact version. Review RELEASES.md before any upgrade. |
| `gymnasium` | `0.29.1` | Hard pin. Do not upgrade until TorchRL formally supports Gymnasium ≥ 1.0. |
| `torchrl` | `0.6.x` stable | Check PyPI for latest compatible with pinned torch version. |
| `torch` (ROCm) | `2.6+` via `rocm/pytorch:latest` base | ROCm 6.4 supports PyTorch 2.6+. ROCm 7.1.1 supports PyTorch 2.9. |
| `mlflow` | `3.1.0+` | MLflow 3.x stable as of March 2026. |
| `redis` (Python) | `5.0+` | Client library for NautilusTrader cache backend. |
| `pyarrow` | `15.0+` | Required by NautilusTrader `ParquetDataCatalog`. |
| `numpy` | `<2.0` | NautilusTrader compatibility constraint. |

---

## Architectural decision log

### ADR-001-v2 — TCP bridge replaces threading.Queue

**Status:** Accepted (supersedes original ADR-001)

**Context:** Research confirmed TorchRL's `ParallelEnv` spawns OS subprocesses via `mp_start_method='spawn'`. A `threading.Queue` does not cross process boundaries and would silently deliver no data or raise `RuntimeError` at runtime.

**Decision:** Replace `threading.Queue` with a `NautilusServer` running an `asyncio` TCP socket server in the main process (port 5000). Each of the 1500 `TradingGymnasiumEnv` subprocesses holds one persistent TCP connection and identifies itself with its `agent_id`.

**Alternatives rejected:**
- **Unix Domain Sockets (UDS):** Higher performance but requires shared Podman volumes and complex permission management. Rejected for POC to favor implementation speed.
- **ZeroMQ / gRPC:** Excellent for scaling but adds dependency weight and complexity for a single-host POC.

**Data format:** Raw `float32` bytes. No pickle. `1.2 MB/step` — negligible over TCP.

**Consequences:**
- `NautilusServer` must start and be ready before `ParallelEnv` spawns.
- `ulimits.nofile` must be increased to 65536 in `compose.yml`.
- Port 5000 must be reachable from the `rl-trainer` container.

---

### ADR-002 — Replay buffer in CPU RAM only

**Status:** Accepted

**Context:** 500K transitions × ~2 KB each ≈ 1 GB. The GPU has 16 GB VRAM shared with model weights and activations.

**Decision:** Store the replay buffer entirely in CPU RAM (`LazyTensorStorage`). Transfer only the active minibatch (2048 × ~2 KB ≈ 4 MB) to GPU for each gradient step.

**Consequences:** CPU→GPU transfer per step is ~4 MB, well within PCIe bandwidth. VRAM remains available for model weights, activations, and Adam optimiser state.

---

### ADR-003 — `ipc: host` on compute containers

**Status:** Accepted

**Context:** `ParallelEnv` uses `torch.multiprocessing` with POSIX shared memory for zero-copy tensor passing between the main process and 1500 subprocess workers. Podman's default isolated IPC namespace often limits `/dev/shm` and prevents cross-container shared memory access.

**Decision:** Set `ipc: host` on both `rl-env` and `rl-trainer`. This gives both containers access to the host's IPC namespace and full `/dev/shm`.

**Security tradeoff:** `ipc: host` reduces IPC isolation. Acceptable on a single-purpose training host. Not appropriate for multi-tenant or shared environments.

**Alternative considered:** `ipc: service:rl-env` (share between specific containers). Rejected because `ParallelEnv` subprocesses within the same container also need it, and Podman Compose's `ipc: service:` syntax has limited support.

---

### ADR-004 — Single shared policy (shared `nn.Module` across all 1500 agents)

**Status:** Accepted (default; overridable)

**Context:** 1500 agents trade 50 different symbols. A per-symbol policy would require 50 separate models, multiplying memory and training complexity.

**Decision:** Train a single shared actor-critic. The symbol identity (`symbol_id`) is included in the observation as a one-hot or learned embedding, allowing the policy to condition on which symbol it is trading.

**Alternative:** Per-symbol policy (50 separate models, 30 seeds each). Higher expressivity, much higher memory cost. Revisit post-POC.

---

### ADR-005 — MLflow as primary tracking backend (not W&B)

**Status:** Accepted

**Context:** W&B was considered as the primary tracker due to richer sweep visualisation. As of September 2025, W&B services have known regional access restrictions.

**Decision:** MLflow is the primary backend — self-hosted in Podman, no external dependency, no regional restrictions. W&B is documented as an optional secondary sink for teams with verified access.

---

## Known risks and mitigations

```mermaid
graph TD
    subgraph HIGH["High impact"]
        R1["NautilusTrader API break\non upgrade\nMitigation: strict version pin\n+ smoke test on upgrade"]
        R2["Gymnasium 1.0 data corruption\nMitigation: hard pin to 0.29.1\n+ CI version check"]
    end
    subgraph MEDIUM["Medium impact"]
        R3["Queue deadlock\n(actor blocked + step() timed out)\nMitigation: timeout=10s in step()\n+ queue backlog alert"]
        R4["Binance rate limit hit\n(429 / 418 error)\nMitigation: position-change gating\n+ RiskEngine rate limit config"]
        R5["GPU OOM during training\nMitigation: minibatch on CPU\nonly minibatch on GPU\n+ VRAM budget tracking"]
    end
    subgraph LOW["Low impact / known"]
        R6["BacktestEngine fill model\nnot representative of live fills\nMitigation: warm-start only;\npaper phase validates live behaviour"]
        R7["Single TradingNode limit\n(1500 actors, one node)\nMitigation: NautilusTrader\nexplicitly designed for this pattern"]
    end
```

---

## Smoke test

A smoke test script validates the full integration pipeline with a minimal configuration before any real training run.

```python
# scripts/smoke_test.py
"""
Smoke test: 2 symbols × 2 seeds = 4 agents, 5 collection steps.
Validates: actor lifecycle, queue bridge, GymWrapper, ParallelEnv, PPO step.
Expected runtime: < 60 seconds.
"""
import subprocess, sys

SMOKE_CONFIG = {
    "mode": "backtest",
    "binance": {"symbols": ["BTCUSDT-PERP", "ETHUSDT-PERP"], "bar_interval": "1-MINUTE"},
    "swarm": {"n_symbols": 2, "seeds_per_symbol": 2, "initial_cash": 10_000},
    "torchrl": {"frames_per_batch": 4, "replay_buffer_capacity": 100, "minibatch_size": 4, "ppo_epochs": 1},
    "ppo": {"clip_epsilon": 0.2, "entropy_coef": 0.1, "value_coef": 0.5,
            "gamma": 0.99, "gae_lambda": 0.95, "learning_rate": 3e-4, "grad_clip": 0.5},
    "hardware": {"device": "cpu", "dtype": "float32"},  # CPU for smoke test
}

def run_smoke_test():
    print("Running smoke test with 4 agents, 5 steps...")
    # [test implementation]
    print("✅ Smoke test passed")

if __name__ == "__main__":
    run_smoke_test()
```

Run inside the env container:
```bash
podman compose exec rl-env python scripts/smoke_test.py
```
