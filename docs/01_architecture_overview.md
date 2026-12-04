# 01 — Architecture Overview

> C4 diagrams (L1 Context → L2 Container → L3 Component), design philosophy, and layer boundaries.

---

## Design Philosophy

The platform is built around three load-bearing decisions, each mapping to a distinct layer with a hard boundary:

| Decision | Responsibility | Boundary |
|----------|---------------|----------|
| **NautilusTrader** as execution & environment core | Data ingestion, order routing, portfolio accounting, risk enforcement | Owns all market state. Nothing bypasses `RiskEngine`. |
| **TorchRL** as RL training layer | Rollout collection, replay buffer, advantage estimation, gradient updates | Owns sampling and learning only. Never touches market state directly. |
| **PyTorch / ROCm** as model layer | `nn.Module` weights, forward pass, backpropagation | Owns parameters only. Receives minibatches, returns `θ`. |

The layers are independently replaceable. Swapping PPO for SAC does not touch the NautilusTrader layer. Swapping Binance for a different exchange does not touch TorchRL.

---

## C4 Level 1 — System Context

> Who uses the system and what external systems does it interact with?

```mermaid
C4Context
  title System Context — RL Crypto Trading Platform

  Person(operator, "Platform Operator", "Data scientist / quant who configures symbols, hyperparameters, and monitors training")

  System_Boundary(platform, "RL Trading Platform") {
    System(rl_platform, "RL Trading Platform", "Trains RL agents on crypto market data. 1500 parallel agents across 50 symbols.")
  }

  System_Ext(binance, "Binance", "Crypto exchange. Provides WebSocket kline streams and REST order API.")
  System_Ext(mlflow_server, "MLflow Tracking Server", "Records experiment runs, metrics, and model artifacts.")
  System_Ext(parquet_catalog, "Parquet Data Catalog", "Historical bar data stored on local disk for backtest warm-start.")

  Rel(operator, rl_platform, "Configures and monitors", "config.yaml / CLI")
  Rel(rl_platform, binance, "Streams kline data from / submits orders to", "WebSocket + REST HTTPS")
  Rel(rl_platform, mlflow_server, "Logs metrics and artifacts to", "HTTP")
  Rel(rl_platform, parquet_catalog, "Reads historical bars from", "Local filesystem")
  Rel(operator, mlflow_server, "Views experiment results in", "Browser")
```

---

## C4 Level 2 — Container Diagram

> What are the independently deployable units (Podman containers / processes)?

```mermaid
C4Container
  title Container Diagram — RL Trading Platform

  Person(operator, "Platform Operator")

  System_Boundary(platform, "RL Trading Platform (single host)") {

    Container(rl_env, "rl-env", "Python 3.12 / NautilusTrader", "Runs 1500 NautilusActor instances and TradingGymnasiumEnv wrappers. Connects to Binance WebSocket in live mode; replays ParquetDataCatalog in backtest mode. CPU only.")

    Container(rl_trainer, "rl-trainer", "Python 3.12 / TorchRL / PyTorch ROCm", "Hosts ParallelEnv, SyncDataCollector, ReplayBuffer, GAE, ClipPPOLoss, and Adam optimizer. Holds the nn.Module on the AMD GPU. Reads rollouts from rl-env, updates weights, broadcasts theta back.")

    Container(data_catalog, "data-catalog", "Python 3.12 / NautilusTrader CLI", "Downloads historical Binance klines via REST API and writes them to the ParquetDataCatalog volume. Run once before warm-start training.")

    ContainerDb(catalog_vol, "ParquetDataCatalog", "Apache Parquet on local volume", "Historical bar data for all 50 symbols. Mounted read-only by rl-env during backtest.")

    ContainerDb(redis, "Redis", "Redis 7", "Optional NautilusTrader cache backend. Stores account state and instrument definitions across restarts.")

    Container(mlflow_svc, "mlflow", "Python / MLflow 3.x", "Self-hosted MLflow tracking server. Stores run metadata, metrics, and model artifacts on a local volume.")

    ContainerDb(mlflow_vol, "MLflow Store", "SQLite + local artifact store", "Persists all experiment data. Survives container restarts.")
  }

  System_Ext(binance, "Binance", "WebSocket + REST API")

  Rel(operator, rl_env, "Launches via", "podman-compose up")
  Rel(operator, mlflow_svc, "Views results in", "Browser :5000")
  Rel(rl_env, binance, "Streams kline data / submits orders", "WebSocket + HTTPS")
  Rel(rl_env, catalog_vol, "Reads historical bars", "Filesystem (backtest mode)")
  Rel(rl_env, redis, "Persists cache (optional)", "TCP 6379")
  Rel(rl_env, rl_trainer, "Sends rollout TensorDicts", "Shared IPC / Unix socket")
  Rel(rl_trainer, rl_env, "Broadcasts updated theta", "Shared memory / multiprocessing")
  Rel(rl_trainer, mlflow_svc, "Logs metrics + checkpoints", "HTTP 5000")
  Rel(data_catalog, binance, "Downloads historical klines", "REST HTTPS")
  Rel(data_catalog, catalog_vol, "Writes Parquet files", "Filesystem")
  Rel(mlflow_svc, mlflow_vol, "Persists runs and artifacts", "Filesystem")
```

---

## C4 Level 3 — Component Diagram: rl-env container

> Internal components of the environment container.

```mermaid
C4Component
  title Component Diagram — rl-env container

  Container_Boundary(rl_env_boundary, "rl-env (Podman container)") {

    Component(swarm_builder, "SwarmBuilder", "Python / nautilus_layer/swarm_builder.py", "Constructs the 50×30 agent grid. Assigns symbol_id and seed_id to each NautilusActor. Registers all actors with the shared TradingNode or BacktestEngine.")

    Component(nautilus_actor, "NautilusActor ×1500", "Python / nautilus_layer/actor.py", "Subscribes to bars for its assigned symbol. Receives on_bar() events. Pushes observations to threading.Queue. Submits orders via NautilusTrader ExecutionEngine.")

    Component(gym_env, "TradingGymnasiumEnv ×1500", "Python / env_layer/trading_gym_env.py", "gymnasium.Env subclass. Wraps one NautilusActor. Provides reset() and step() interface. Pulls from threading.Queue (thread-safe bridge).")

    Component(feature_builder, "FeatureBuilder", "Python / env_layer/feature_builder.py", "Pluggable component. Converts closed Bar objects into float32 feature vectors for the observation space.")

    Component(reward_fn, "RewardFn", "Python / env_layer/reward_fn.py", "Pluggable component. Computes scalar reward from (prev_state, action, next_state). Ships PBRS default; replaceable without changing platform code.")

    Component(live_runner, "LiveRunner", "Python / nautilus_layer/live_runner.py", "Configures and starts TradingNode with Binance data and execution clients. Used in paper and testnet modes.")

    Component(backtest_runner, "BacktestRunner", "Python / nautilus_layer/backtest_runner.py", "Configures and runs BacktestEngine with ParquetDataCatalog. Used in warm-start mode. Runs at max CPU speed.")
  }

  Rel(swarm_builder, nautilus_actor, "Instantiates and registers")
  Rel(nautilus_actor, gym_env, "Pushes obs/reward via threading.Queue")
  Rel(gym_env, nautilus_actor, "Calls submit_order(action)")
  Rel(nautilus_actor, feature_builder, "Passes Bar to")
  Rel(gym_env, reward_fn, "Calls with state transition")
  Rel(live_runner, nautilus_actor, "Provides TradingNode event loop to")
  Rel(backtest_runner, nautilus_actor, "Provides BacktestEngine event loop to")
```

---

## C4 Level 3 — Component Diagram: rl-trainer container

> Internal components of the trainer container.

```mermaid
C4Component
  title Component Diagram — rl-trainer container

  Container_Boundary(trainer_boundary, "rl-trainer (Podman container)") {

    Component(collector, "SyncDataCollector", "TorchRL / torchrl_layer/collector.py", "Drives rollout collection across all 1500 ParallelEnv workers. Assembles TensorDict batches of shape [1500 × obs_dim].")

    Component(parallel_env, "ParallelEnv ×1500", "TorchRL / torchrl_layer/collector.py", "Spawns 1500 subprocess workers, each hosting one GymWrapper around one TradingGymnasiumEnv.")

    Component(replay_buffer, "ReplayBuffer", "TorchRL / torchrl_layer/replay_buffer.py", "LazyTensorStorage on CPU RAM, capacity 500K. SamplerWithoutReplacement for on-policy PPO. Flushed after each learner epoch.")

    Component(gae, "GAE", "TorchRL / torchrl_layer/trainer.py", "Generalised Advantage Estimation. gamma=0.99, lambda=0.95. Runs in-place on minibatch TensorDicts.")

    Component(ppo_loss, "ClipPPOLoss", "TorchRL / torchrl_layer/trainer.py", "clip_epsilon=0.2, entropy_coef=0.1, value_coef=0.5. Returns dict of scalar losses.")

    Component(optimizer, "Adam", "PyTorch / torchrl_layer/trainer.py", "lr=3e-4, grad_clip=0.5. Updates actor-critic nn.Module on HIP device.")

    Component(broadcaster, "PolicyBroadcaster", "Python / torchrl_layer/policy_broadcaster.py", "After each optimiser step, copies updated state_dict to all 1500 ParallelEnv worker processes via multiprocessing shared memory.")

    Component(model, "ActorCritic nn.Module", "PyTorch / model/base_actor_critic.py", "Architecture-agnostic stub. fp32 weights on torch.device('cuda') (AMD ROCm via HIP). Provides policy logits and value estimate.")

    Component(mlflow_logger, "MLflowLogger", "Python / observability/mlflow_logger.py", "Logs per-agent and per-group metrics to MLflow tracking server. Manages run hierarchy: experiment → parent run (symbol) → child run (agent).")
  }

  Rel(parallel_env, collector, "Provides steps to")
  Rel(collector, replay_buffer, "Deposits TensorDict batches into")
  Rel(replay_buffer, gae, "Samples minibatches to")
  Rel(gae, ppo_loss, "Passes advantage-augmented TensorDict to")
  Rel(ppo_loss, optimizer, "Returns loss scalars to")
  Rel(optimizer, model, "Updates weights of")
  Rel(model, collector, "Provides policy for action selection in")
  Rel(optimizer, broadcaster, "Triggers weight broadcast via")
  Rel(broadcaster, parallel_env, "Pushes updated theta to all workers in")
  Rel(ppo_loss, mlflow_logger, "Sends loss metrics to")
  Rel(optimizer, mlflow_logger, "Sends training step metadata to")
```

---

## Layer boundary summary

```mermaid
graph LR
    subgraph HOST["Host Machine (single node)"]
        subgraph ENV["rl-env container (CPU)"]
            NT["NautilusTrader\nTradingNode / BacktestEngine\nRiskEngine · Portfolio"]
            ACTORS["1500 × NautilusActor\n50 symbols × 30 seeds"]
            GYMS["1500 × TradingGymnasiumEnv\nthreading.Queue bridge"]
            NT <-->|"on_bar / submit_order"| ACTORS
            ACTORS <-->|"obs queue / reward queue"| GYMS
        end

        subgraph TRAINER["rl-trainer container (GPU)"]
            PENV["ParallelEnv\n1500 subprocess workers"]
            COL["SyncDataCollector"]
            RB["ReplayBuffer\nCPU RAM"]
            LRN["GAE → PPO → Adam\nGPU (ROCm)"]
            NN["nn.Module\ntorch.device('cuda')"]
            PENV --> COL --> RB --> LRN --> NN
        end

        GYMS <-->|"IPC / shared memory"| PENV
        NN -->|"broadcast θ"| PENV
    end

    MLFLOW["MLflow\nTracking Server"]
    BINANCE["Binance\nWebSocket"]
    CATALOG["ParquetDataCatalog\nlocal volume"]

    NT <-->|"kline stream\norder submission"| BINANCE
    NT -->|"reads bars (backtest)"| CATALOG
    LRN -->|"metrics + artifacts"| MLFLOW
```
