# RL Trading Platform

Reinforcement learning training platform for 1500 parallel agents across 50 Binance crypto
symbols. NautilusTrader handles all market data and order execution. TorchRL drives PPO
training. PyTorch runs on an AMD GPU via ROCm. The platform is model-agnostic — architecture
is defined in `model/` and plugged in at runtime.

**Current sprint:** See `docs/09_roadmap.md`. Do not jump ahead of the active sprint's exit
criteria.

---

## Architecture in one line per layer

| Layer | Process | Owns |
|-------|---------|------|
| `nautilus_layer/` | Main process (`rl-env` container) | Market data, order execution, risk, portfolio |
| `env_layer/` | Main process + subprocess clients | Gymnasium bridge, observations, rewards |
| `torchrl_layer/` | `rl-trainer` container | Rollout collection, replay buffer, PPO, weight broadcast |
| `model/` | `rl-trainer` container | `nn.Module` actor-critic, fp32, `torch.device("cuda")` |
| `observability/` | `rl-trainer` container | MLflow logging, health monitoring |

**The bridge between layers:** `NautilusServer` in `nautilus_layer/nautilus_server.py` runs an
asyncio TCP server in the main process (Port 5000). Each `TradingGymnasiumEnv` subprocess
connects to this port and identifies itself via its `agent_id`. Raw float32 bytes only —
no pickle. Future optimizations (UDS, ZeroMQ, gRPC) are documented in `docs/04_environment_layer.md`.

---

## Specialized AI Skills

Activate these skills via `activate_skill` to ensure technical integrity and efficient research.

| Skill | When to Activate |
|-------|------------------|
| `rl-trading-expert` | Implementing or modifying NautilusActors, the TCP bridge, or TorchRL loops. |
| `tdd-expert` | Before writing any functional code. Enforces Red-Green-Refactor cycle. |
| `technical-researcher` | Exploring new algorithms, ROCm optimizations, or solving obscure bugs. |
| `doc-updater` | When updating design docs to ensure cross-file synchronization. |

---

## Python & Package Management (uv)

- **Python Version**: Hard mandate for **3.14+**.
- **Execution**: Always use `uv run` instead of `python` for local execution.
- **Dependency Addition**: Use `uv add <package>` to update `pyproject.toml`.
- **Environment**: Local development uses the `.venv` created by `uv`.

---

## Project structure

```
rl_trading_platform/
├── main.py                          # entry point — MODE=backtest|paper|testnet
├── config.yaml                      # single source of truth for all parameters
├── pyproject.toml                   # uv project definition and dependencies
├── nautilus_layer/
│   ├── actor.py                     # NautilusActor — on_bar, on_order_filled, submit_order
│   ├── nautilus_server.py           # asyncio TCP server — main process bridge
│   ├── swarm_builder.py             # builds 50×30 actor grid
│   ├── backtest_runner.py           # BacktestEngine setup
│   └── live_runner.py               # TradingNode setup (paper + testnet)
├── env_layer/
│   ├── trading_gym_env.py           # gymnasium.Env TCP client — runs in subprocesses
│   ├── feature_builder.py           # pluggable: Bar → float32 feature vector
│   ├── reward_fn.py                 # pluggable: (state, action, next) → float
│   └── obs_normaliser.py            # Welford running mean/std — saved in checkpoint
├── torchrl_layer/
│   ├── collector.py                 # ParallelEnv + SyncDataCollector
│   ├── replay_buffer.py             # LazyTensorStorage CPU RAM, SamplerWithoutReplacement
│   ├── trainer.py                   # GAE + ClipPPOLoss + Adam, synchronous PPO loop
│   └── policy_broadcaster.py        # push updated state_dict to all 1500 workers
├── model/
│   └── base_actor_critic.py         # nn.Module stub — plug architecture in here
├── observability/
│   ├── mlflow_logger.py             # run hierarchy: experiment → group → agent
│   └── health_monitor.py            # TCP queue backlog, rate limit alerts
├── data/
│   └── catalog_builder.py           # download historical bars → ParquetDataCatalog
├── scripts/
│   └── smoke_test.py                # 4-agent × 10-step integration test — run first
└── containers/
    ├── Dockerfile.env               # python:3.12-slim + NautilusTrader + Gymnasium
    ├── Dockerfile.trainer           # rocm/pytorch:latest + TorchRL
    └── Dockerfile.catalog           # python:3.12-slim + NautilusTrader (run-once)
```

---

## Essential commands

```bash
# Build all images
podman-compose build

# Download historical data (run once before any training)
podman-compose run --rm data-catalog

# Start backtest warm-start (default mode)
MODE=backtest podman-compose up -d

# Watch logs
podman-compose logs -f rl-trainer
podman-compose logs -f rl-env

# Run the smoke test (Sprint 2 gate — must pass before enabling GPU training)
podman-compose exec rl-env uv run python scripts/smoke_test.py

# Run local unit tests (requires tdd-expert guidance)
uv run pytest

# Open MLflow UI
open http://localhost:5000

# Switch to paper mode after warm-start completes
podman-compose down rl-env rl-trainer
MODE=paper podman-compose up -d rl-env rl-trainer

# Verify ROCm GPU inside trainer container
podman-compose exec rl-trainer rocm-smi --showuse
podman-compose exec rl-trainer uv run python -c "import torch; print(torch.cuda.is_available())"
```

---

## Hard constraints — read before writing any code

These will silently break the system if violated. Full rationale in `docs/08_constraints.md`.

| Rule | Why |
|------|-----|
| `torch.device("cuda")` — never `"hip"` or `"rocm"` | PyTorch ROCm HIP backend reuses the CUDA interface. Other strings raise `RuntimeError`. |
| `gymnasium==0.29.1` — never upgrade | Gymnasium 1.0 auto-reset corrupts TorchRL `ParallelEnv` buffer data. Hard pin. |
| `threading.Queue` **cannot** bridge to subprocesses | `ParallelEnv` spawns OS subprocesses. Use `NautilusServer` TCP. See §04. |
| PPO update is synchronous — no background thread | Concurrent collect+learn = stale off-policy data = unstable training. Collector must pause during update. |
| Save `RunningNormaliser` state with checkpoint | Restoring model without normaliser = wrong input scale in live mode. Silent correctness bug. |
| `pids_limit: 20000` in compose.yml | 1500 subprocesses × ~10 threads each = ~15K PIDs. Podman default is 4096. |
| `ulimits.nofile: 65536` in compose.yml | 1500 TCP sockets exhaust the default 1024 fd limit. |
| NautilusTrader version pinned — do not upgrade mid-experiment | Beta software; breaking changes between minor releases. |
| Indicators need warmup | `NautilusActor` must not push obs until `config.env.warmup_bars` bars processed. NaN obs corrupt GAE. |
| MLflow: log group-level metrics by default | 1500 child runs × per-step metrics = millions of DB rows. SQLite will become unusable. Per-agent logging is debug-only via `config.observability.debug_agents`. |

---

## Key design decisions (with docs pointers)

- **Why TCP, not `multiprocessing.Queue`?** → `docs/04_environment_layer.md` § ADR-001-v2
- **Why PPO must be synchronous?** → `docs/05_torchrl_training.md` § PPO synchronous update
- **Why replay buffer on CPU not GPU?** → `docs/05_torchrl_training.md` § Replay buffer
- **Why `ipc: host` on both compute containers?** → `docs/02_docker_infrastructure.md` § Inter-container communication
- **bfloat16 — why not yet?** → `docs/05_torchrl_training.md` § ADR-ROCm-001
- **Why PostgreSQL for MLflow at scale?** → `docs/06_observability.md` § Switching to PostgreSQL

---

## Code conventions

- All Python is 3.12+. Type hints on all function signatures.
- uv for package management
- `numpy < 2.0` — NautilusTrader compatibility constraint.
- No logic in `main.py` beyond mode dispatch and startup sequencing.
- `config.yaml` is the single source of truth. Never hardcode a hyperparameter in Python.
- New pluggable components (`FeatureBuilder`, `RewardFn`) must subclass the ABC in their respective files and be registered in `config.yaml`.
- Checkpoints always save both model and normaliser: `{"model": state_dict, "normaliser": normaliser.state_dict()}`.
- All MLflow logging goes through `MLflowLogger` — never call `mlflow.*` directly from training code.

---

## Testing

```bash
# Smoke test — must pass at end of Sprint 2 before any GPU training
podman-compose exec rl-env uv run python scripts/smoke_test.py
# Expected: 4 agents × 10 steps, check_env_specs() passes, all obs finite float32

# Full integration test (Sprint 3+)
podman-compose exec rl-env uv run python scripts/smoke_test.py --full
```

The smoke test is the Sprint 2 gate. Do not proceed to Sprint 3 until `check_env_specs()` passes cleanly with 4 agents. A spec mismatch discovered at 1500 agents with the GPU learner running is much harder to debug.

---

## Reference docs

For deep-dives, read these — do not rely on memory:

- **Full architecture + C4 diagrams** → `docs/01_architecture_overview.md`
- **Podman Compose config + Dockerfiles** → `docs/02_podman_infrastructure.md`
- **NautilusTrader threading model, swarm topology, actor lifecycle** → `docs/03_nautilus_layer.md`
- **TCP bridge, warmup, normaliser, phases** → `docs/04_environment_layer.md`
- **PPO training loop, VRAM budget, bfloat16 ADR** → `docs/05_torchrl_training.md`
- **MLflow hierarchy, metric schema, PostgreSQL migration** → `docs/06_observability.md`
- **Backtest + live sequence diagrams, rate limit analysis** → `docs/07_data_flow.md`
- **All constraints, ADRs, pinned deps** → `docs/08_constraints.md`
- **Sprint exit criteria and risk tables** → `docs/09_roadmap.md`
