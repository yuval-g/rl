# Hard Constraints for RL Trading Platform

| # | Constraint | Severity | Detail |
|---|-----------|----------|--------|
| 1 | **Gymnasium pin** | 🔴 Hard | Pin `gymnasium==0.29.1`. Gymnasium 1.0 auto-reset corrupts ParallelEnv step counting. |
| 2 | **NautilusTrader pin** | 🔴 Hard | Pin to specific release (e.g. `1.219.0`). |
| 3 | **ROCm device string** | 🔴 Hard | Always `torch.device("cuda")`. |
| 4 | **ipc: host** | 🔴 Hard | Required for PyTorch shared memory across compute containers. |
| 5 | **Single TradingNode** | 🔴 Hard | All 1500 actors share one node. |
| 6 | **TCP Bridge** | 🔴 Hard | MUST use TCP sockets (Port 5000) for IPC across subprocesses. |
| 7 | **pids_limit: 20000** | 🔴 Hard | Essential for 1500 agents × threads. |
| 8 | **ulimit nofile: 65536** | 🔴 Hard | Required for 1500 concurrent socket fds. |
| 9 | **Normaliser in Checkpoint**| 🔴 Hard | `RunningNormaliser` state MUST be in `model_weights.pth`. |
| 10| **Synchronous PPO** | 🔴 Hard | Collector MUST pause during learner updates. |
| 11| **Indicator Warmup** | 🟡 Operational| `NautilusActor` skip pushing until `warmup_bars` processed. |
| 12| **float32 only** | 🟡 Informational| TF32 not on ROCm. Use float32 for stability. |
| 13| **Order Rate Limit** | 🟡 Operational| 1200/min. Use `|Δpos| < 0.01` gating. |
| 14| **PostgreSQL MLflow** | 🟡 Operational| Switch from SQLite for multi-day scaling. |
