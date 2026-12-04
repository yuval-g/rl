# 02 — Podman Infrastructure

> Service topology, Compose configuration, ROCm device mapping, inter-container communication, and Containerfiles.

---

## Service topology

The platform runs as five Podman Compose services on a single host. Each service has a single, clearly scoped responsibility and can be started, stopped, rebuilt, and inspected independently.

```mermaid
graph TD
    subgraph COMPOSE["podman compose (single host)"]
        ENV["rl-env\nCPU-only\nNautilusTrader + Gymnasium\n1500 agents"]
        TRAINER["rl-trainer\nAMD GPU (ROCm)\nTorchRL + PyTorch\nPPO learner"]
        CATALOG["data-catalog\nCPU\nHistorical bar downloader\nRun-once / on-demand"]
        MLFLOW["mlflow\nCPU\nTracking server\nport 5000"]
        REDIS["redis\nCPU\nNautilusTrader cache\nOptional"]
    end

    VOL_CAT[("catalog_data\nParquet volume")]
    VOL_MLF[("mlflow_data\nSQLite + artifacts")]
    VOL_CKPT[("checkpoints\nmodel_weights.pth")]

    CATALOG -->|"writes"| VOL_CAT
    ENV -->|"reads (backtest)"| VOL_CAT
    TRAINER -->|"writes checkpoints"| VOL_CKPT
    ENV -->|"reads weights"| VOL_CKPT
    MLFLOW -->|"persists"| VOL_MLF
    TRAINER -->|"logs metrics HTTP:5000"| MLFLOW
    ENV <-->|"TCP:5000\nrollouts + theta"| TRAINER
    ENV <-->|"TCP:6379"| REDIS
```

---

## Service responsibilities

| Service | Base image | GPU? | Restart policy | Purpose |
|---------|-----------|------|----------------|---------|
| `rl-env` | `python:3.12-slim` (custom) | No | `unless-stopped` | All NautilusTrader, NautilusActor, and TradingGymnasiumEnv instances. Exposes TCP port 5000 for RL training loop. |
| `rl-trainer` | `rocm/pytorch:latest` (custom) | Yes — `/dev/kfd` + `/dev/dri` | `unless-stopped` | TorchRL collector, replay buffer, PPO learner, Adam optimiser, weight broadcaster. Connects to `rl-env:5000`. |
| `data-catalog` | `python:3.12-slim` (custom) | No | `no` (run-once) | Downloads historical Binance klines and writes ParquetDataCatalog. Run with `podman compose run data-catalog`. |
| `mlflow` | `ghcr.io/mlflow/mlflow:v3.x` | No | `unless-stopped` | Self-hosted MLflow tracking server on port 5000. |
| `redis` | `redis:7-alpine` | No | `unless-stopped` | Optional NautilusTrader cache backend. Disable by removing from Compose if not needed. |

---

## `compose.yml`

```yaml
name: rl-trading

volumes:
  catalog_data:    # ParquetDataCatalog — historical bars
  mlflow_data:     # MLflow runs, metrics, artifacts
  checkpoints:     # model_weights.pth — shared between env and trainer

networks:
  rl_net:
    driver: bridge

services:

  # ─── Data catalog builder (run-once) ────────────────────────────────────
  data-catalog:
    build:
      context: .
      dockerfile: containers/Dockerfile.catalog
    volumes:
      - catalog_data:/app/data/catalog
      - ./config.yaml:/app/config.yaml:ro
    environment:
      - BINANCE_API_KEY=${BINANCE_API_KEY}
      - BINANCE_API_SECRET=${BINANCE_API_SECRET}
    networks:
      - rl_net
    restart: "no"
    command: python -m data.catalog_builder

  # ─── Redis (optional NautilusTrader cache) ───────────────────────────────
  redis:
    image: redis:7-alpine
    networks:
      - rl_net
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 3

  # ─── MLflow tracking server ──────────────────────────────────────────────
  mlflow:
    image: ghcr.io/mlflow/mlflow:v3.1.0
    ports:
      - "5000:5000"
    volumes:
      - mlflow_data:/mlflow
    networks:
      - rl_net
    restart: unless-stopped
    command: >
      mlflow server
        --host 0.0.0.0
        --port 5000
        --backend-store-uri sqlite:////mlflow/mlflow.db
        --default-artifact-root /mlflow/artifacts
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
      interval: 15s
      timeout: 5s
      retries: 5

  # ─── Environment container (CPU) ─────────────────────────────────────────
  rl-env:
    build:
      context: .
      dockerfile: containers/Dockerfile.env
    depends_on:
      redis:
        condition: service_healthy
      mlflow:
        condition: service_healthy
    ports:
      - "5000:5000"                            # Expose TCP bridge for POC
    volumes:
      - catalog_data:/app/data/catalog:ro      # read-only in backtest
      - checkpoints:/app/checkpoints           # reads latest theta
      - ./config.yaml:/app/config.yaml:ro
    environment:
      - BINANCE_API_KEY=${BINANCE_API_KEY}
      - BINANCE_API_SECRET=${BINANCE_API_SECRET}
      - MLFLOW_TRACKING_URI=http://mlflow:5000
      - REDIS_URI=redis://redis:6379
      - MODE=${MODE:-backtest}
    networks:
      - rl_net
    # Required: PyTorch multiprocessing (ParallelEnv workers) uses /dev/shm.
    # ipc: host uses the host's IPC namespace — avoids the 64MB default /dev/shm limit.
    ipc: host
    # 1500 ParallelEnv subprocesses + NautilusTrader threads + Python overhead.
    # Default Podman pids_limit is often the host kernel default, but needs to be explicit.
    # Each subprocess needs ~3–5 OS threads (Python, Tokio, asyncio). Budget 10 per agent.
    pids_limit: 20000
    ulimits:
      nofile:
        soft: 65536
        hard: 65536          # each TCP socket consumes one fd; 1500 agents = 1500+ fds
    cap_add:
      - SYS_PTRACE
    security_opt:
      - seccomp:unconfined
    restart: unless-stopped
    command: python main.py --mode ${MODE:-backtest}

  # ─── Trainer container (AMD GPU via ROCm) ────────────────────────────────
  rl-trainer:
    build:
      context: .
      dockerfile: containers/Dockerfile.trainer
    depends_on:
      rl-env:
        condition: service_started
      mlflow:
        condition: service_healthy
    volumes:
      - checkpoints:/app/checkpoints           # writes updated theta
      - ./config.yaml:/app/config.yaml:ro
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow:5000
      - RL_ENV_HOST=rl-env
      - RL_ENV_PORT=5000
      - PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx1100}   # set for your GPU arch
      - HIP_VISIBLE_DEVICES=0
      - AMD_VISIBLE_DEVICES=0
    devices:
      - /dev/kfd                               # AMD GPU kernel fusion driver
      - /dev/dri                               # Direct Rendering Infrastructure
    group_add:
      - video                                  # required for /dev/dri access
    # Must match rl-env IPC namespace so ParallelEnv subprocess workers
    # can communicate with the trainer via shared memory.
    ipc: host
    # ParallelEnv spawns 1500 subprocesses inside this container too (collector side).
    pids_limit: 20000
    ulimits:
      nofile:
        soft: 65536
        hard: 65536
    cap_add:
      - SYS_PTRACE
    security_opt:
      - seccomp:unconfined
    healthcheck:
      # Verify ROCm GPU is responsive before accepting traffic.
      # rocm-smi exits 0 if at least one GPU is detected and healthy.
      test: ["CMD", "rocm-smi", "--showuse"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 30s    # allow ROCm runtime to initialise before first check
    networks:
      - rl_net
    restart: unless-stopped
    command: python -m torchrl_layer.trainer
```

---

## Containerfiles

### `containers/Dockerfile.env` — environment container (CPU only)

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# System deps: build tools for NautilusTrader Rust extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git libssl-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install Rust (required by NautilusTrader)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

COPY requirements.env.txt .
RUN pip install --no-cache-dir -r requirements.env.txt

COPY . .

CMD ["python", "main.py", "--mode", "backtest"]
```

### `containers/Dockerfile.trainer` — trainer container (AMD ROCm GPU)

```dockerfile
# AMD prebuilt base: ROCm + PyTorch + all HIP libraries pre-validated
FROM rocm/pytorch:latest

WORKDIR /app

# Install TorchRL and project Python deps on top of the AMD base
# Note: torch is already installed in the base image — do not reinstall
COPY requirements.trainer.txt .
RUN pip install --no-cache-dir -r requirements.trainer.txt

COPY . .

CMD ["python", "-m", "torchrl_layer.trainer"]
```

### `containers/Dockerfile.catalog` — catalog builder (CPU, run-once)

```dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl libssl-dev pkg-config git \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

COPY requirements.env.txt .
RUN pip install --no-cache-dir -r requirements.env.txt

COPY . .

CMD ["python", "-m", "data.catalog_builder"]
```

---

## `requirements.env.txt` (rl-env container)

```
nautilus_trader==1.219.0
gymnasium==0.29.1
numpy<2.0
redis>=5.0
mlflow>=3.1.0
pyarrow>=15.0
```

## `requirements.trainer.txt` (rl-trainer container)

```
# torch is pre-installed in rocm/pytorch base image — do NOT add torch here
torchrl>=0.6.0
tensordict>=0.6.0
mlflow>=3.1.0
numpy<2.0
```

---

## ROCm device mapping — critical details

```mermaid
graph LR
    subgraph HOST["Host (Ubuntu 22.04 + ROCm driver)"]
        KFD["/dev/kfd\nKernel Fusion Driver\nGPU memory allocation"]
        DRI["/dev/dri\nDirect Rendering Infrastructure\nGPU command submission"]
        VID["video group\nrequired for /dev/dri access"]
    end
    subgraph TRAINER["rl-trainer container"]
        PYTORCH["torch.device('cuda')\nmaps to AMD GPU via HIP\nROCm kernel calls"]
    end
    KFD -->|"devices: /dev/kfd"| TRAINER
    DRI -->|"devices: /dev/dri"| TRAINER
    VID -->|"group_add: video"| TRAINER
```

> **Critical:** The PyTorch device string inside the container is `torch.device("cuda")`. The strings `"hip"` and `"rocm"` are not valid and raise `RuntimeError`. The ROCm HIP backend transparently reuses the CUDA interface.

### GPU architecture environment variable

```bash
# Set in .env file or shell before podman compose up
# Find your GPU arch: rocminfo | grep 'Name:' | grep gfx
export PYTORCH_ROCM_ARCH=gfx1100   # RX 7900 XTX / 7900 XT
# export PYTORCH_ROCM_ARCH=gfx1030 # RX 6800 / 6900 series
# export PYTORCH_ROCM_ARCH=gfx90a  # Instinct MI210 / MI250
```

---

## Inter-container communication

```mermaid
sequenceDiagram
    participant ENV as rl-env container
    participant TRAINER as rl-trainer container
    participant MLFLOW as mlflow container

    Note over ENV,TRAINER: TCP Bridge (Port 5000) used for POC simplicity.<br/>Future: switch to UDS or ZeroMQ for zero-copy IPC.

    ENV->>ENV: ParallelEnv spawns 1500 worker subprocesses
    TRAINER->>ENV: Connects to rl-env:5000 (1500 parallel TCP streams)
    ENV->>TRAINER: Sends rollout observations + rewards
    TRAINER->>TRAINER: GAE → PPO → Adam → updated θ
    TRAINER->>ENV: Broadcasts updated theta via TCP streams
    TRAINER->>MLFLOW: mlflow.log_metrics() via HTTP :5000
    TRAINER->>TRAINER: torch.save(state_dict, /app/checkpoints/model_weights.pth)
    ENV->>ENV: Workers reload /app/checkpoints/model_weights.pth<br/>at start of each collection step
```

> **Why TCP Port 5000?**
> For this POC, TCP is selected for its ease of implementation and native Podman network support without requiring shared volumes for socket files. This simplifies deployment and debugging across different environments.

---

## Common operations

```bash
# 1. Create .env file
cat > .env << 'EOF'
BINANCE_API_KEY=your_key
BINANCE_API_SECRET=your_secret
PYTORCH_ROCM_ARCH=gfx1100
MODE=backtest
EOF

# 2. Build all images
podman compose build

# 3. Run catalog builder (once, before training)
podman compose run --rm data-catalog

# 4. Start all services for backtest warm-start
MODE=backtest podman compose up -d

# 5. Watch trainer logs
podman compose logs -f rl-trainer

# 6. Watch environment logs
podman compose logs -f rl-env

# 7. Open MLflow UI
open http://localhost:5000

# 8. Switch to testnet mode (after warm-start completes)
podman compose down rl-env rl-trainer
MODE=testnet podman compose up -d rl-env rl-trainer

# 9. Execute smoke test inside env container
podman compose exec rl-env python scripts/smoke_test.py

# 10. Force rebuild a single service (e.g. after code change)
podman compose build rl-trainer && podman compose up -d rl-trainer
```

---

## Health check and dependency order

```mermaid
graph LR
    REDIS["redis\nhealthcheck: redis-cli ping"]
    MLFLOW["mlflow\nhealthcheck: curl /health"]
    ENV["rl-env\ndepends_on: redis ✓, mlflow ✓"]
    TRAINER["rl-trainer\ndepends_on: rl-env started, mlflow ✓"]
    CATALOG["data-catalog\nno depends_on\nrun manually"]

    REDIS -->|"healthy"| ENV
    MLFLOW -->|"healthy"| ENV
    ENV -->|"service_started"| TRAINER
    MLFLOW -->|"healthy"| TRAINER
```

> `rl-env` waits for Redis and MLflow to be healthy before starting. `rl-trainer` waits for `rl-env` to have started (not healthy — NautilusTrader does not expose a health endpoint). If NautilusTrader startup is slow, add a `sleep` guard in `main.py` or implement a readiness check that polls the actor registry.
