# 05 — TorchRL Training Layer

> ParallelEnv wrapping chain, PPO training loop, replay buffer design, weight broadcasting, and ROCm configuration.

---

## Environment wrapping chain

```mermaid
graph LR
    A1["TradingGymnasiumEnv\nagent(symbol=0, seed=0)"]
    A2["TradingGymnasiumEnv\nagent(symbol=0, seed=1)"]
    AN["TradingGymnasiumEnv\nagent(symbol=49, seed=29)"]

    W1["GymWrapper\nTensorDict interface\ndevice=cpu"]
    W2["GymWrapper"]
    WN["GymWrapper"]

    PENV["ParallelEnv\nnum_workers=1500\nspawns subprocesses\nbatch_size=[1500]"]

    COL["SyncDataCollector\nframes_per_batch=1500\ntotal_frames=-1"]

    A1 --> W1
    A2 --> W2
    AN --> WN
    W1 --> PENV
    W2 --> PENV
    WN --> PENV
    PENV --> COL
```

> **Gymnasium version pin:** `gymnasium==0.29.1` is a hard requirement. Gymnasium 1.0 introduced an auto-reset mechanism that corrupts `ParallelEnv` step counting and pollutes the replay buffer with overlapping trajectories at episode boundaries. TorchRL does not support Gymnasium ≥ 1.0 at this time.

### Factory function (called inside each subprocess)

```python
# torchrl_layer/collector.py
from functools import partial
from torchrl.envs import GymWrapper, ParallelEnv
from torchrl.collectors import SyncDataCollector

def make_env(symbol_id: int, seed: int, config: dict) -> GymWrapper:
    """Factory called inside each ParallelEnv subprocess."""
    actor = NautilusActor(
        symbol=config["binance"]["symbols"][symbol_id],
        symbol_id=symbol_id,
        seed=seed,
    )
    gym_env = TradingGymnasiumEnv(
        actor=actor,
        feature_dim=config["env"]["feature_dim"],
        action_mode=config["env"]["action_mode"],
    )
    return GymWrapper(gym_env, device="cpu")

def build_collector(config: dict, policy_module) -> SyncDataCollector:
    symbols = config["binance"]["symbols"]
    n_seeds = config["swarm"]["seeds_per_symbol"]

    env_fns = [
        partial(make_env, symbol_id=sid, seed=seed, config=config)
        for sid in range(len(symbols))
        for seed in range(n_seeds)
    ]

    parallel_env = ParallelEnv(
        num_workers=len(env_fns),
        create_env_fn=env_fns,
        device="cpu",   # observations remain on CPU; only minibatches go to GPU
    )

    return SyncDataCollector(
        create_env_fn=parallel_env,
        policy=policy_module,
        frames_per_batch=config["torchrl"]["frames_per_batch"],
        total_frames=-1,  # infinite for live training
        device="cpu",
        storing_device="cpu",
    )
```

---

## PPO synchronous update — clarifying "async"

The `07_data_flow.md` doc previously described an "async PPO update (background thread)." This phrasing was imprecise and is corrected here.

**Standard PPO is synchronous and strictly on-policy.** The correct sequence per iteration is:

```
collect(1500 frames) → extend(buffer) → K PPO epochs → flush(buffer) → broadcast(θ) → repeat
```

**The collector blocks during the learner update.** There is no background thread. If collection and learning ran truly concurrently without flushing, data collected under the old policy would contaminate updates from the new policy — this is "stale PPO" and produces noticeably unstable training.

> **If you want true async throughput**, the right algorithm is SAC or TD3 with a permanent replay buffer. Switching is an explicit post-POC option (see §08 ADR-002 notes). Do not try to make PPO async without re-evaluating the algorithm choice.

---

## PPO on-policy data flow

```mermaid
graph TD
    COL["SyncDataCollector\ncollect() → TensorDict[1500]"]
    RB["ReplayBuffer\nLazyTensorStorage (CPU)\ncapacity=500K\nSamplerWithoutReplacement"]
    MINI["Minibatch TensorDict[2048]\nmoved to torch.device('cuda')"]
    GAE["GAE\ngamma=0.99 λ=0.95\nin-place advantage + returns"]
    LOSS["ClipPPOLoss\nclip_ε=0.2 entropy=0.1 value=0.5"]
    OPT["Adam lr=3e-4\ngrad_clip=0.5"]
    MODEL["nn.Module\nfp32 on ROCm GPU"]
    BCAST["PolicyBroadcaster\nstate_dict → all 1500 workers"]
    FLUSH["replay_buffer.empty()\non-policy correctness"]

    COL -->|"extend"| RB
    RB -->|"sample (epoch loop)"| MINI
    MINI --> GAE --> LOSS --> OPT --> MODEL
    OPT -->|"after all epochs"| BCAST
    OPT -->|"after all epochs"| FLUSH
    BCAST -->|"updated θ"| COL
```

### Full training loop

```python
# torchrl_layer/trainer.py
import torch
import mlflow
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from torchrl.data import ReplayBuffer, LazyTensorStorage, SamplerWithoutReplacement

def run_training(config: dict):
    device = torch.device("cuda")   # AMD GPU via ROCm HIP — NOT "hip" or "rocm"

    # Build model, collector, buffer, loss modules
    actor_critic = build_actor_critic(config).to(device)
    collector    = build_collector(config, policy_module=actor_critic.get_policy_operator())
    advantage_fn = GAE(
        gamma=config["ppo"]["gamma"],
        lmbda=config["ppo"]["gae_lambda"],
        value_network=actor_critic.get_value_operator(),
        average_gae=True,
    )
    loss_fn = ClipPPOLoss(
        actor_network=actor_critic.get_policy_operator(),
        critic_network=actor_critic.get_value_operator(),
        clip_epsilon=config["ppo"]["clip_epsilon"],
        entropy_coef=config["ppo"]["entropy_coef"],
        critic_coef=config["ppo"]["value_coef"],
        normalize_advantage=True,
    )
    optimizer = torch.optim.Adam(
        loss_fn.parameters(),
        lr=config["ppo"]["learning_rate"],
    )
    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(config["torchrl"]["replay_buffer_capacity"]),
        sampler=SamplerWithoutReplacement(drop_last=False),
        batch_size=config["torchrl"]["minibatch_size"],
    )
    broadcaster = PolicyBroadcaster(collector.env)

    global_step = 0
    with mlflow.start_run(run_name="ppo_training") as run:
        mlflow.log_params(config["ppo"])

        for tensordict_data in collector:             # one collection step = 1500 frames
            replay_buffer.extend(tensordict_data)

            # PPO: multiple gradient epochs over the same rollout data
            for epoch in range(config["torchrl"].get("ppo_epochs", 4)):
                for minibatch in replay_buffer:       # SamplerWithoutReplacement
                    minibatch = minibatch.to(device)  # CPU → GPU (only the minibatch)

                    advantage_fn(minibatch)           # in-place GAE computation
                    loss_vals = loss_fn(minibatch)

                    total_loss = (
                        loss_vals["loss_objective"]
                        + loss_vals["loss_critic"]
                        + loss_vals["loss_entropy"]
                    )

                    optimizer.zero_grad()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        loss_fn.parameters(),
                        max_norm=config["ppo"]["grad_clip"],
                    )
                    optimizer.step()
                    global_step += 1

                    # Log every N steps to avoid flooding MLflow
                    if global_step % config["observability"]["metric_log_interval_steps"] == 0:
                        mlflow.log_metrics({
                            "loss/policy":  loss_vals["loss_objective"].item(),
                            "loss/value":   loss_vals["loss_critic"].item(),
                            "loss/entropy": loss_vals["loss_entropy"].item(),
                            "loss/total":   total_loss.item(),
                        }, step=global_step)

            # After all PPO epochs: flush buffer (on-policy correctness) + broadcast
            replay_buffer.empty()
            broadcaster.broadcast(actor_critic.state_dict())

            # Periodic checkpoint
            maybe_checkpoint(actor_critic, config, global_step)
```

---

## Replay buffer

```mermaid
graph LR
    subgraph RB["ReplayBuffer (CPU RAM)"]
        STOR["LazyTensorStorage\ncapacity=500,000 transitions\n~1 GB at obs_dim=200"]
        SAMP["SamplerWithoutReplacement\nensures every transition\nused exactly once per epoch"]
        STOR --> SAMP
    end
    COL["SyncDataCollector\n+1500 per bar close"] -->|"extend()"| STOR
    SAMP -->|"sample(2048)"| GPU["GPU minibatch\n2048 × ~2KB = ~4MB\nCPU → GPU transfer"]
    FLUSH["replay_buffer.empty()\nafter each PPO epoch set"] --> STOR
```

**Why the buffer lives on CPU RAM, not GPU VRAM:**

| Location | Size for 500K transitions | Impact |
|----------|--------------------------|--------|
| CPU RAM | ~1 GB | ✅ Fits in 32 GB RAM with headroom |
| GPU VRAM | ~1 GB | ❌ Consumes 6% of 16 GB VRAM; combined with model weights and activations, risks OOM |

Only the active minibatch (~4 MB) is transferred to GPU for each gradient step.

---

## Weight broadcasting

After each PPO update cycle, the new `state_dict` must be pushed to all 1500 `ParallelEnv` subprocess workers so they generate on-policy data in the next collection step.

```mermaid
sequenceDiagram
    participant TRAINER as rl-trainer (main process)
    participant BCAST as PolicyBroadcaster
    participant W1 as Worker subprocess 0
    participant W2 as Worker subprocess 1
    participant WN as Worker subprocess 1499

    TRAINER->>TRAINER: optimizer.step() — new θ
    TRAINER->>BCAST: broadcast(state_dict)
    BCAST->>W1: multiprocessing shared memory: state_dict tensor
    BCAST->>W2: multiprocessing shared memory: state_dict tensor
    BCAST->>WN: multiprocessing shared memory: state_dict tensor
    W1->>W1: policy_module.load_state_dict(new_theta)
    W2->>W2: policy_module.load_state_dict(new_theta)
    WN->>WN: policy_module.load_state_dict(new_theta)
    Note over W1,WN: All workers now use updated policy for next collection step
```

```python
# torchrl_layer/policy_broadcaster.py
import torch
import torch.multiprocessing as mp

class PolicyBroadcaster:
    def __init__(self, parallel_env):
        self.parallel_env = parallel_env

    def broadcast(self, state_dict: dict) -> None:
        """Push updated state_dict to all ParallelEnv worker processes."""
        # Move state dict to shared memory before sending
        shared_state_dict = {
            k: v.share_memory_() for k, v in state_dict.items()
        }
        # ParallelEnv exposes run() to send callables to workers
        def _load_weights(env, sd=shared_state_dict):
            env.unwrapped.actor.policy_module.load_state_dict(sd)

        self.parallel_env.run(_load_weights)
```

---

## ROCm configuration

```mermaid
graph LR
    subgraph CONTAINER["rl-trainer container"]
        TORCH["torch.device('cuda')\nPyTorch HIP backend"]
        HIP["HIP runtime\nROCm kernel execution"]
        TORCH --> HIP
    end
    subgraph HOST["Host"]
        KFD["/dev/kfd\nGPU memory allocation"]
        DRI["/dev/dri\nCommand submission"]
        AMD_GPU["AMD GPU\nfp32 compute"]
        HIP --> KFD
        HIP --> DRI
        KFD --> AMD_GPU
        DRI --> AMD_GPU
    end
```

### Precision

| Dtype | Status on ROCm | Use for |
|-------|---------------|---------|
| `float32` | ✅ Fully stable | All training — actor, critic, GAE, loss, optimiser |
| `float16` | ⚠ Available but less stable than CUDA fp16 | Avoid for POC |
| `bfloat16` | ⚠ Supported on MI300X+; limited on consumer cards | Check `gfx` arch before using |
| `TF32` | ❌ Not supported on ROCm | N/A |

```python
# Correct device and dtype setup
device = torch.device("cuda")          # "cuda" = AMD HIP — NOT "hip" or "rocm"
dtype  = torch.float32                 # explicit; do not rely on default

# Verify at startup
assert torch.cuda.is_available(), "ROCm GPU not found. Check /dev/kfd and /dev/dri."
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

### VRAM budget

```
Total VRAM (example: 16 GB)
├── ROCm runtime overhead            ~500 MB
├── Model weights (actor + critic)   ~50–500 MB      (architecture-dependent)
├── Activations (backward pass)      ~500 MB – 2 GB  (minibatch_size × model_size)
├── Active minibatch on GPU          ~4–20 MB        (2048 × ~2KB)
├── Optimiser state (Adam)           2× model params  (~100–1000 MB)
└── Headroom                         ~10–14 GB        ✅ safe
```

---

## ADR-ROCm-001 — Investigate bfloat16 after POC baseline

**Status:** Deferred (not for Sprint 1–3; revisit in Sprint 4)

**Context:** The audit correctly notes that `bfloat16` is supported on ROCm for `gfx1100` (RX 7900 series) and newer GPUs. Switching from `float32` to `bfloat16` would roughly double VRAM efficiency (16 GB → effective ~32 GB equivalent) and meaningfully accelerate matrix multiplications.

**Why deferred, not rejected:** The POC must first establish a stable `float32` baseline with verified convergence. Switching precision before the model converges makes debugging ambiguous — any instability could be either the architecture, the reward function, or the precision. Prove correctness in `float32` first.

**How to evaluate bfloat16 in Sprint 4:**

```python
# Test: does your gfx arch support bfloat16?
import torch
assert torch.cuda.is_available()
# Attempt a bf16 matmul; raises RuntimeError on unsupported hardware
x = torch.randn(64, 64, dtype=torch.bfloat16, device="cuda")
y = torch.matmul(x, x)
print("bfloat16 supported:", y.dtype)

# If supported, enable in trainer:
dtype  = torch.bfloat16
# Use torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) for mixed precision
# Keep optimiser state in float32 (standard practice):
from torch.optim import Adam
optimizer = Adam(model.parameters(), lr=3e-4)  # Adam state always float32
```

**Risks to monitor if bfloat16 is enabled:**
- GAE advantage estimation: verify that accumulated discounted returns do not lose precision over long episodes (bfloat16 has 7 mantissa bits vs float32's 23).
- Value function loss: MSE on large PnL values may lose precision. Consider normalising returns before computing loss.
- TorchRL's `ClipPPOLoss` is written for float32; test with `check_env_specs()` after switching.
