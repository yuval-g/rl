# Layer 4 — Agent Training

## Responsibility

The distributed RL core. Runs a large population of parallel agents through the simulation environment, aggregates their experience, updates the shared policy, and evaluates checkpoints for promotion to live trading.

---

## Training Loop Overview

```mermaid
graph TD
    PS[Policy Server\nGlobal weights θ]

    PS -->|Broadcast θ| A1[Agent 1\nrollout + env]
    PS -->|Broadcast θ| A2[Agent 2\nrollout + env]
    PS -->|Broadcast θ| A3[Agent 3\nrollout + env]
    PS -->|Broadcast θ| AN[Agent N\nrollout + env]

    A1 -->|Gradients ∇θ| GA[Gradient Aggregator]
    A2 -->|Gradients ∇θ| GA
    A3 -->|Gradients ∇θ| GA
    AN -->|Gradients ∇θ| GA

    GA -->|Mean gradient + clip| OPT[Optimizer\nAdam + LR schedule]
    OPT -->|Updated θ| PS

    PS -->|Checkpoint| EV[Eval Harness\nOOS + regime tests]
    EV -->|Scorecard| PG[Promotion Gate]
    PG -->|Pass| PAPER[Paper Trading]
    PG -->|Fail| PS
```

---

## Subsystem Specifications

### Policy Model

The core neural network that maps observations to actions. Kept deliberately lean.

```mermaid
graph TD
    OBS[Observation Tensor\nW × F + account state]

    OBS --> ENC[Temporal Encoder]

    subgraph ENC["Temporal Encoder (choose one)"]
        LSTM[LSTM\nfor sequential dependencies]
        TRANS[Small Transformer\n2–4 heads, 2 layers]
        MLP[MLP with flattened input\nbaseline / ablation]
    end

    ENC --> SHARED[Shared Trunk\nFC layers]

    SHARED --> ACTOR[Actor Head\nπ — action distribution]
    SHARED --> CRITIC[Critic Head\nV — state value estimate]

    ACTOR --> ACT_OUT[Action output\nfactored discrete or continuous]
    CRITIC --> VAL_OUT[Value output\nscalar V\(s\)]
```

**Model size targets:**

| Component | Size |
|-----------|------|
| Temporal encoder | 1–2 layers, hidden dim 128–256 |
| Shared trunk | 2 FC layers, hidden dim 256 |
| Actor head | 1 FC layer → action space dim |
| Critic head | 1 FC layer → scalar |
| Total parameters | < 500K (target) |

**Action space design:**

```mermaid
graph LR
    ACT[Action Space] --> DIR[Direction\nLONG / FLAT / SHORT]
    ACT --> SIZE[Size\ndiscrete: 25% / 50% / 75% / 100% of max]
    ACT --> INST[Instrument\nif multi-asset]

    DIR --> COMBO[Factored discrete\ntotal actions = 3 × 4 = 12]
    SIZE --> COMBO
```

A factored discrete action space is recommended over continuous for initial development. It is easier to explore, easier to debug, and sufficient for most single-instrument strategies.

**Training algorithm:** Proximal Policy Optimization (PPO) is the recommended baseline.

| Property | Reason |
|----------|--------|
| On-policy | Gradient estimates are unbiased for the current policy |
| Clipped surrogate | Prevents large destabilizing policy updates |
| Works well with parallel rollouts | Designed for the synchronous actor setup |
| Reliable baseline | Well-understood hyperparameter sensitivity |

---

### Agent Pool

N parallel simulation environments, each running an independent episode with the current policy weights.

```mermaid
graph TD
    subgraph POOL["Agent Pool (N workers)"]
        subgraph W1["Worker 1"]
            E1[Sim Env]
            R1[Rollout Buffer]
            G1[Local Gradient]
            E1 --> R1 --> G1
        end
        subgraph W2["Worker 2"]
            E2[Sim Env]
            R2[Rollout Buffer]
            G2[Local Gradient]
            E2 --> R2 --> G2
        end
        subgraph WN["Worker N"]
            EN[Sim Env]
            RN[Rollout Buffer]
            GN[Local Gradient]
            EN --> RN --> GN
        end
    end

    G1 --> SYNC[Sync Coordinator]
    G2 --> SYNC
    GN --> SYNC
```

**Episode diversity strategy:**

Each worker is assigned a different episode to maximize training signal diversity:

| Diversity axis | Mechanism |
|---------------|-----------|
| Time period | Randomly sampled non-overlapping windows from training set |
| Market regime | Stratified sampling across high-vol, low-vol, trending, ranging periods |
| Starting conditions | Randomized account size ±20%, randomized warmup length |
| Instrument | If multi-asset, different instruments per worker |

**Worker count scaling:**

| Hardware | Recommended N |
|----------|--------------|
| Development (single machine, 8 cores) | 8–16 |
| Small cluster (4 nodes × 16 cores) | 32–64 |
| Production scale | 256–1024 |

Memory per worker ≈ observation window × features × float32 × rollout length ≈ 60 × 40 × 4 × 2048 ≈ 20 MB. Workers are CPU-bound; GPUs are only needed for the policy update step.

---

### Sync Coordinator

Manages the training epoch boundary and the gradient aggregation protocol.

```mermaid
sequenceDiagram
    participant PS as Policy Server
    participant SC as Sync Coordinator
    participant W1 as Worker 1
    participant W2 as Worker 2
    participant WN as Worker N

    PS->>W1: θ (current weights)
    PS->>W2: θ
    PS->>WN: θ

    Note over W1,WN: All workers run rollouts in parallel

    W1->>SC: ∇θ₁ (done)
    W2->>SC: ∇θ₂ (done)
    WN->>SC: ∇θₙ (done)

    Note over SC: Wait for quorum (e.g. 90% of workers)

    SC->>SC: Aggregate gradients
    SC->>PS: Apply update → θ'
    PS->>W1: θ' (next epoch)
    PS->>W2: θ'
    PS->>WN: θ'
```

**Synchronization modes:**

| Mode | Description | Trade-off |
|------|-------------|-----------|
| Synchronous (all workers) | Wait for all N before update | Maximum data efficiency, slower |
| Synchronous with quorum | Wait for K of N (e.g. 90%) | Tolerates slow workers |
| Asynchronous | Update as gradients arrive | Faster wall-clock, staleness bias |

Recommended: **synchronous with quorum (K=0.9·N)**. This provides near-full data efficiency while tolerating stragglers (slow episode windows, cache misses).

---

### Gradient Aggregator

Combines local gradients from all workers into a single update applied to the global policy.

**Aggregation pipeline:**

```mermaid
graph LR
    G1[∇θ₁] --> AGG
    G2[∇θ₂] --> AGG
    GN[∇θₙ] --> AGG

    subgraph AGG["Gradient Aggregator"]
        MEAN[Mean\nacross workers]
        CLIP[Gradient Clipping\nmax norm = 0.5]
        NOISE[Optional: noise injection\nfor exploration]
    end

    MEAN --> CLIP --> NOISE --> OPT[Optimizer\nApply to θ]
```

**Gradient clipping** (norm clipping at 0.5) is mandatory. Individual worker episodes may encounter unusual market conditions that produce extreme gradient magnitudes. Without clipping, a single bad episode can corrupt the global policy.

---

### Eval Harness

Periodically freezes the current policy checkpoint and evaluates it on held-out out-of-sample data.

```mermaid
graph TD
    CKP[Policy Checkpoint\nfrozen weights θ*]

    CKP --> OOS[OOS Backtest\nheld-out time period]
    CKP --> REG1[Regime: High Volatility]
    CKP --> REG2[Regime: Low Volatility]
    CKP --> REG3[Regime: Trending]
    CKP --> REG4[Regime: Ranging]
    CKP --> CRISIS[Stress Period\ncrises, flash crashes]

    OOS --> SCORE[Scorecard]
    REG1 --> SCORE
    REG2 --> SCORE
    REG3 --> SCORE
    REG4 --> SCORE
    CRISIS --> SCORE

    SCORE --> PG[Promotion Gate]
```

**Scorecard metrics:**

| Metric | Description | Target (indicative) |
|--------|-------------|---------------------|
| Sharpe ratio (annualized) | Primary risk-adjusted return metric | > 1.0 |
| Max drawdown | Worst peak-to-trough in OOS | < 15% |
| Win rate | Fraction of profitable trades | > 45% |
| Profit factor | Gross profit / gross loss | > 1.3 |
| Sharpe regime consistency | Std of Sharpe across regimes | < 0.5 |
| Avg trade duration | Mean bars per closed trade | Instrument-specific |
| Turnover | Trades per episode | Not too high (cost control) |

Evaluation frequency: every 100 training epochs during early training, every 500 epochs once training stabilizes.

---

### Promotion Gate

A rule-based test that decides when a checkpoint is ready for paper trading.

```mermaid
graph TD
    SC[Scorecard]

    SC --> T1{Sharpe OOS\n≥ threshold?}
    SC --> T2{Max drawdown\n≤ limit?}
    SC --> T3{Regime consistency\npasses?}
    SC --> T4{No degenerate\nbehavior?}
    SC --> T5{Improvement over\nprevious best?}

    T1 -->|No| FAIL[Fail — continue training]
    T2 -->|No| FAIL
    T3 -->|No| FAIL
    T4 -->|No| FAIL
    T5 -->|No| FAIL

    T1 -->|Yes| VOTE
    T2 -->|Yes| VOTE
    T3 -->|Yes| VOTE
    T4 -->|Yes| VOTE
    T5 -->|Yes| VOTE

    VOTE{All criteria\npassed?} -->|Yes| PAPER[Promote to\nPaper Trading]
    VOTE -->|No| FAIL
```

**Degenerate behavior checks:**
- Action entropy below threshold (policy collapsed to always doing the same thing)
- Turnover above threshold (churning — maximizing transaction costs)
- Position held for > 80% of episodes without trading (refusing to trade)
- Sharpe on training set >> Sharpe on OOS (clear overfitting)

**Promotion is a one-way gate per checkpoint.** A promoted checkpoint enters paper trading. If paper trading performance degrades below a threshold, the gate triggers a rollback to the previous best checkpoint, not a continuation of training from the degraded state.
