# Layer Boundaries & Ownership

| Layer | Process | Owns |
|-------|---------|------|
| `nautilus_layer/` | Main process (`rl-env`) | Market data, execution, risk, portfolio |
| `env_layer/` | Main process + subprocesses | Gymnasium bridge, obs, rewards |
| `torchrl_layer/` | `rl-trainer` | Collection, replay buffer, PPO updates |
| `model/` | `rl-trainer` | `nn.Module` weights, forward/backward |
| `observability/` | `rl-trainer` | MLflow logging, health monitor |
