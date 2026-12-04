# RL Crypto Trading Platform — Documentation

> **Version:** 1.1 · **Date:** March 2026 · **Status:** POC Design — Pre-Implementation

---

## Document Map

| File | Contents |
|------|----------|
| [`01_architecture_overview.md`](./01_architecture_overview.md) | C4 diagrams (Context → Container → Component), system philosophy, layer boundaries |
| [`02_podman_infrastructure.md`](./02_podman_infrastructure.md) | Podman service topology, Compose config, ROCm device mapping, inter-container communication |
| [`03_nautilus_layer.md`](./03_nautilus_layer.md) | NautilusTrader internals, swarm topology (50×30), threading model, backtest/live config |
| [`04_environment_layer.md`](./04_environment_layer.md) | TCP bridge, observation/action/reward design, execution phase progression |
| [`05_torchrl_training.md`](./05_torchrl_training.md) | PPO training loop, ParallelEnv wrapping chain, replay buffer, weight broadcasting |
| [`06_observability.md`](./06_observability.md) | MLflow run hierarchy, metric schema, health monitoring, alerting |
| [`07_data_flow.md`](./07_data_flow.md) | Backtest warm-start flow, live training flow, Binance rate-limit analysis |
| [`08_constraints.md`](./08_constraints.md) | All known constraints, risks, pinned dependencies, decision log |
| [`09_roadmap.md`](./09_roadmap.md) | 4-phase implementation roadmap and sprint-level tasks |

---

## Quick-start summary

```
Platform = NautilusTrader (data/execution) + TorchRL (RL training) + PyTorch/ROCm (model)

Run mode:  backtest warm-start  →  paper  →  testnet
Scale:     50 symbols × 30 seeds = 1500 agents
Algorithm: PPO (on-policy, platform is algo-agnostic)
Hardware:  single AMD GPU via ROCm — device string = torch.device("cuda")

Services (Podman Compose):
  rl-env       — NautilusTrader + Gymnasium environments (CPU only)
  rl-trainer   — TorchRL + PyTorch learner (ROCm GPU access)
  data-catalog — ParquetDataCatalog builder and server
  mlflow       — Experiment tracking server
  redis        — Optional NautilusTrader cache backend
```

---

## Key constraints at a glance

| Constraint | Value |
|-----------|-------|
| `gymnasium` | Pin to `==0.29.1` — hard requirement |
| `nautilus_trader` | Pin to specific release (e.g. `1.219.0`) |
| PyTorch device string | `torch.device("cuda")` — not `"hip"` or `"rocm"` |
| ROCm precision | `float32` only — TF32 not supported |
| Binance order rate limit | 1200 orders/min — use position-change gating |
| `ipc` in Podman | `ipc: host` on all compute containers (PyTorch multiprocessing) |
