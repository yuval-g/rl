# 06 — Observability

> MLflow run hierarchy, metric schema, health monitoring, and alerting.

---

## MLflow as primary tracking backend

MLflow is self-hosted in the `mlflow` Podman service. It requires no cloud vendor, has no regional access restrictions, and integrates directly with PyTorch via `mlflow.pytorch`.

> **Scale warning:** 1500 child runs per experiment will make the MLflow UI extremely sluggish. At 1500 runs × metrics every 50 steps × many hours of training, the SQLite backend will accumulate millions of rows. Two mitigations are mandatory:
>
> 1. **Log per-agent metrics at low frequency or not at all by default.** Only log aggregated group-level metrics during normal training. Enable per-agent logging for specific seeds only when debugging a regression.
> 2. **Switch the MLflow backend from SQLite to PostgreSQL** before any multi-day run. SQLite does not handle concurrent writes from 1500 child runs gracefully. See the `mlflow` service config below for how to swap the backend store URI.

```mermaid
graph TD
    TRAINER["rl-trainer container\ntrainer.py"] -->|"HTTP :5000"| MLFLOW["mlflow container\nTracking Server"]
    MLFLOW --> DB["mlflow_data volume\nSQLite backend\n+ artifact store"]
    OPS["Operator\nbrowser"] -->|"port 5000"| MLFLOW
    MLFLOW --> UI["MLflow UI\nExperiments · Runs · Metrics\nArtifacts · Model Registry"]
```

---

## Run hierarchy

The MLflow experiment is structured to mirror the swarm topology exactly.

```mermaid
graph TD
    EXP["Experiment\n'rl_crypto_poc'\nOne per training session"]

    subgraph PARENTS["50 parent runs (one per symbol)"]
        P0["Parent run: BTCUSDT-PERP\ngroup_id=0\ntags: symbol, mode, git_sha"]
        P1["Parent run: ETHUSDT-PERP\ngroup_id=1"]
        PN["... Parent run: SYMBOL49"]
    end

    subgraph CHILDREN0["30 child runs under BTCUSDT-PERP"]
        C0_0["Child run: symbol=0 seed=0\nagent_id=ACTOR-000-000"]
        C0_1["Child run: symbol=0 seed=1"]
        C0_N["... seed=29"]
    end

    EXP --> P0
    EXP --> P1
    EXP --> PN
    P0 --> C0_0
    P0 --> C0_1
    P0 --> C0_N
```

### MLflow logger implementation

```python
# observability/mlflow_logger.py
import mlflow

class MLflowLogger:
    def __init__(self, config: dict):
        mlflow.set_tracking_uri(config["observability"]["mlflow_tracking_uri"])
        mlflow.set_experiment(config["observability"]["mlflow_experiment_name"])
        self.run_map: dict[tuple, str] = {}   # (symbol_id, seed) → run_id

    def start_runs(self, symbols: list[str], n_seeds: int) -> None:
        for symbol_id, symbol in enumerate(symbols):
            with mlflow.start_run(run_name=symbol, tags={"symbol": symbol, "level": "group"}) as parent:
                parent_id = parent.info.run_id
                for seed in range(n_seeds):
                    with mlflow.start_run(
                        run_name=f"{symbol}-seed{seed:03d}",
                        nested=True,
                        tags={"symbol": symbol, "seed": str(seed), "level": "agent"},
                    ) as child:
                        self.run_map[(symbol_id, seed)] = child.info.run_id

    def log_agent_metrics(
        self,
        symbol_id: int,
        seed: int,
        metrics: dict,
        step: int,
    ) -> None:
        run_id = self.run_map[(symbol_id, seed)]
        with mlflow.start_run(run_id=run_id, nested=True):
            mlflow.log_metrics(metrics, step=step)

    def log_group_metrics(self, symbol_id: int, metrics: dict, step: int) -> None:
        # Log aggregated metrics to the parent run
        ...
```

---

## Metric schema and logging strategy

### Default: group-level only (normal training)

During normal training, only log aggregated group-level metrics. This keeps the MLflow database manageable and the UI responsive.

| Metric key | Logged by | Frequency |
|-----------|-----------|-----------|
| `group/mean_return` | Parent run (per symbol) | Every epoch |
| `group/return_std` | Parent run | Every epoch |
| `group/sharpe` | Parent run | Every epoch |
| `group/best_seed_return` | Parent run | Every epoch |
| `loss/policy` | Experiment-level | Every `metric_log_interval_steps` |
| `loss/value` | Experiment-level | Every `metric_log_interval_steps` |
| `loss/entropy` | Experiment-level | Every `metric_log_interval_steps` |
| `infra/queue_backlog` | Health monitor | Every 30s if > 0 |
| `infra/steps_per_second` | Experiment-level | Every minute |

### Debug mode: per-agent logging for a specific seed

Enable via `config.yaml`:

```yaml
observability:
  debug_agents:              # only these agents get child-run logging
    - {symbol_id: 0, seed: 3}
    - {symbol_id: 7, seed: 12}
  debug_log_interval_steps: 10
```

```python
# In MLflowLogger.log_agent_metrics()
def log_agent_metrics(self, symbol_id, seed, metrics, step):
    if not self._is_debug_agent(symbol_id, seed):
        return                    # skip — not in debug_agents list
    run_id = self.run_map[(symbol_id, seed)]
    with mlflow.start_run(run_id=run_id, nested=True):
        mlflow.log_metrics(metrics, step=step)
```

### Full per-agent metric schema (debug mode only)

| Metric key | Description |
|-----------|-------------|
| `perf/episode_return` | Cumulative reward this episode |
| `perf/sharpe_ratio` | Rolling Sharpe over last 100 episodes |
| `perf/max_drawdown` | Max drawdown (negative) this episode |
| `perf/win_rate` | Fraction of profitable episodes |
| `perf/realised_pnl` | Total realised PnL this episode |
| `loss/policy` | `ClipPPOLoss` objective |
| `loss/value` | Value function MSE |
| `loss/entropy` | Entropy bonus |
| `infra/queue_backlog` | UDS obs queue depth — alert if sustained > 0 |
| `infra/steps_per_second` | Collection throughput |

### Switching to PostgreSQL for multi-day runs

```yaml
# podman-compose.yml — mlflow service
mlflow:
  command: >
    mlflow server
      --host 0.0.0.0
      --port 5000
      --backend-store-uri postgresql://mlflow:mlflow@postgres:5432/mlflow
      --default-artifact-root /mlflow/artifacts
# Add postgres service to compose:
  postgres:
    image: postgres:16-alpine
    environment: {POSTGRES_USER: mlflow, POSTGRES_PASSWORD: mlflow, POSTGRES_DB: mlflow}
    volumes: [mlflow_pg:/var/lib/postgresql/data]
```

### Artifacts logged at checkpoints

| Artifact | When | Content |
|---------|------|---------|
| `model_weights.pth` | Every 600s | `torch.save(state_dict, ...)` |
| `config.yaml` | At run start | Full config snapshot |
| `requirements.txt` | At run start | Dependency pin snapshot |
| `mlflow.pytorch` model | At run end / on demand | MLflow model format for registry |

---

## Health monitoring

```python
# observability/health_monitor.py
import time, threading, mlflow

class HealthMonitor:
    def __init__(self, actors: list, config: dict, global_step_fn):
        self.actors = actors
        self.config = config
        self.global_step_fn = global_step_fn
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def _run(self):
        interval = self.config["observability"].get("health_interval_seconds", 30)
        while True:
            time.sleep(interval)
            self._check_queue_backlogs()

    def _check_queue_backlogs(self):
        step = self.global_step_fn()
        total_backlog = 0
        for actor in self.actors:
            obs_backlog = actor._obs_q.qsize()
            rew_backlog = actor._reward_q.qsize()
            total_backlog += obs_backlog + rew_backlog
            if obs_backlog > 2 or rew_backlog > 2:
                # Per-agent backlog alert
                mlflow.log_metrics({
                    "infra/queue_backlog": obs_backlog,
                }, step=step)

        if total_backlog > len(self.actors):
            # System-wide alert — more than one item queued per agent on average
            print(f"⚠ ALERT: Sustained queue backlog across {len(self.actors)} agents. "
                  f"Total queued items: {total_backlog}. "
                  "Learner may be bottlenecked. Consider reducing n_agents or bar frequency.")
```

---

## Alerting thresholds

```mermaid
graph LR
    subgraph NORMAL["Normal operation"]
        Q0["queue_backlog = 0\n✅ Learner keeping up"]
        FPS["steps_per_second > 1400\n✅ Full throughput"]
        BUF["buffer_fill_ratio > 0.02\n✅ Sufficient experience"]
    end
    subgraph WARN["Warning — investigate"]
        Q1["queue_backlog > 0\nfor > 60s\n⚠ Learner lagging"]
        FPS2["steps_per_second < 1000\n⚠ Worker bottleneck"]
    end
    subgraph CRIT["Critical — operator action required"]
        Q2["queue_backlog sustained\n> maxsize/2 per agent\n🔴 Data loss risk"]
        OOM["CUDA OOM error\n🔴 Reduce minibatch_size"]
        RATELIM["Binance 429 / 418 error\n🔴 Order rate limit hit"]
    end
```

---

## Viewing results

```bash
# Open MLflow UI (accessible from host browser)
open http://localhost:5000

# Useful MLflow CLI queries
mlflow runs list --experiment-name rl_crypto_poc
mlflow artifacts download --run-id <run_id> --artifact-path model_weights.pth

# Compare group-level Sharpe across symbols in one epoch
# → Use MLflow UI "Compare runs" with filter: tags.level = "group"
```
