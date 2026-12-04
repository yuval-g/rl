# Layer 3 — Simulation Environment

## Responsibility

The simulation environment is the world the agents interact with during training. It must be **stateful, fast, and realistic**. The fidelity of this layer directly determines how well the trained policy transfers to live trading.

---

## Environment Loop

```mermaid
sequenceDiagram
    participant A as Agent
    participant MS as Market Simulator
    participant PE as Portfolio Engine
    participant RG as Risk Guard
    participant RS as Reward Shaper
    participant OB as Observation Builder

    A->>MS: action (order intent)
    MS->>MS: Compute fill: slippage, partial fill, latency
    MS->>PE: Fill confirmation + executed price/volume
    PE->>PE: Update positions, cash, PnL
    PE->>RG: Current portfolio state
    RG->>RG: Check all hard constraints
    RG-->>PE: Constraint violations (if any)
    PE->>RS: Portfolio delta (step PnL, costs, drawdown)
    RS->>A: reward r
    OB->>A: next observation s'
    Note over A,OB: Episode ends when terminal condition met
```

---

## Subsystem Specifications

### Market Simulator

Models order execution with realistic market impact and costs. This is the component most responsible for backtest-to-live divergence — invest heavily here.

```mermaid
graph TD
    ACT[Agent Action\norder intent]

    ACT --> OT[Order Type Router]

    OT --> MKT[Market Order Path]
    OT --> LMT[Limit Order Path]

    MKT --> SLIP[Slippage Model\nf of size vs avg volume]
    MKT --> COM[Commission Calculator]
    MKT --> LAT[Latency Model]

    LMT --> QUEUE[Queue Position Estimator]
    LMT --> PROB[Fill Probability Model]

    SLIP --> FILL[Fill Engine]
    COM --> FILL
    LAT --> FILL
    QUEUE --> FILL
    PROB --> FILL

    FILL --> CONF[Fill Confirmation\nprice, volume, fees]
```

**Slippage model specification:**

| Order size relative to bar volume | Slippage estimate |
|----------------------------------|------------------|
| < 1% of bar volume | 0.5 × spread |
| 1–5% | 1.0 × spread |
| 5–15% | 1.5–3.0 × spread (linear) |
| > 15% | Market impact model (square-root law) |

The slippage parameters are calibrated from live fill data and updated periodically. The model must be **conservative** — it is better to under-trade in simulation than to discover real costs in live trading.

**Costs modeled:**
- Bid-ask spread (half-spread per side)
- Exchange commission (per share or per contract)
- Borrow cost for short positions (annualized rate applied per bar)
- Margin interest (if leveraged)
- STT / regulatory fees (instrument-specific)

**Rejection scenarios modeled:**
- Insufficient cash / margin
- Position exceeds instrument limit
- Order submitted outside market hours
- Price outside circuit breaker band

---

### Portfolio Engine

Maintains the ground truth of account state throughout the episode.

```mermaid
graph LR
    FILL[Fill Confirmation]

    subgraph PE["Portfolio Engine"]
        POS[Position Ledger\nper symbol: units, avg cost]
        CASH[Cash Account\nfree cash, margin used]
        PNL[PnL Calculator\nunrealized + realized]
        LEV[Leverage Monitor\ngross + net exposure]
    end

    FILL --> POS
    POS --> PNL
    POS --> LEV
    PNL --> CASH
    LEV --> CASH

    CASH --> STATE[Portfolio State\nsnapshot for Risk Guard]
    PNL --> STATE
    LEV --> STATE
```

**State variables maintained:**

| Variable | Description |
|----------|-------------|
| `positions` | Dict: symbol → {units, avg\_cost, side} |
| `cash` | Available cash (post-margin) |
| `margin_used` | Sum of margin requirements across positions |
| `gross_exposure` | Sum of absolute position notional values |
| `net_exposure` | Long notional − short notional |
| `unrealized_pnl` | Mark-to-market PnL on open positions |
| `realized_pnl` | Cumulative closed-trade PnL this episode |
| `peak_equity` | Running maximum of total equity |
| `current_drawdown` | (peak\_equity − current\_equity) / peak\_equity |

---

### Risk Guard

Enforces hard constraints as a non-learnable layer. The agent must discover how to operate within these constraints through training — they are never relaxed.

```mermaid
graph TD
    STATE[Portfolio State]

    STATE --> C1{Max drawdown\nexceeded?}
    STATE --> C2{Position size\nexceeded?}
    STATE --> C3{Gross exposure\nexceeded?}
    STATE --> C4{Daily loss limit\nexceeded?}
    STATE --> C5{Max open\npositions?}

    C1 -->|Yes| TERM[Terminate Episode\nnegative reward]
    C2 -->|Yes| BLOCK[Block Action\nreturn NOOP]
    C3 -->|Yes| BLOCK
    C4 -->|Yes| TERM
    C5 -->|Yes| BLOCK

    C1 -->|No| PASS[Pass Through]
    C2 -->|No| PASS
    C3 -->|No| PASS
    C4 -->|No| PASS
    C5 -->|No| PASS
```

**Default constraint parameters (configurable per training run):**

| Constraint | Default value | Behavior on breach |
|-----------|---------------|-------------------|
| Max drawdown from peak | 20% | Terminate episode |
| Max single position size | 10% of equity | Block action |
| Max gross exposure | 150% of equity | Block action |
| Max net exposure | 100% of equity | Block action |
| Daily loss limit | 5% of equity | Terminate episode |
| Max simultaneous positions | 10 | Block action |

---

### Reward Shaper

Translates portfolio outcomes into the training signal. This is the most consequential design decision in the platform — a poorly designed reward leads to reward hacking, degenerate behavior, or failure to learn.

```mermaid
graph TD
    PNL_STEP[Step PnL\nraw dollar change]
    COST[Transaction Costs\ncommissions + spread]
    DD[Drawdown Delta\nchange in drawdown this step]
    POS_HOLD[Position Holding\ncost of holding risk]
    ENTROPY[Action Entropy\nexploration bonus]

    PNL_STEP --> R[Reward Function]
    COST --> R
    DD --> R
    POS_HOLD --> R
    ENTROPY --> R

    R --> SHAPED["r = α·sharpe_contribution\n  − β·drawdown_penalty\n  − γ·transaction_costs\n  − δ·holding_cost\n  + ε·entropy_bonus"]
```

**Reward function components:**

| Term | Weight | Description |
|------|--------|-------------|
| Sharpe contribution | α (primary) | Step return / rolling volatility — risk-adjusted return |
| Drawdown penalty | β | Penalizes increases in drawdown from peak |
| Transaction cost | γ | Direct cost of commissions and spread per trade |
| Holding cost | δ | Small per-bar cost of holding a position (discourages infinite holding) |
| Entropy bonus | ε | Encourages action diversity during early training |

**Key design principles:**
- The reward is computed **per bar**, not per trade, so the agent receives frequent feedback
- The Sharpe-based formulation naturally penalizes both low returns and high volatility
- Weights (α, β, γ, δ, ε) are hyperparameters tuned during training — they should be versioned and logged
- Entropy bonus is annealed toward zero as training matures

---

### Episode Manager

Defines the temporal scope of each training episode and manages the reset protocol.

```mermaid
graph LR
    HIST[Historical Dataset\ntrain split] --> SAMPLER[Episode Sampler]

    SAMPLER --> EP1[Episode 1\nrandom window]
    SAMPLER --> EP2[Episode 2\nrandom window]
    SAMPLER --> EPN[Episode N\nrandom window]

    EP1 --> RESET[Env Reset\ninitial state]
    EP2 --> RESET
    EPN --> RESET

    RESET --> SIM[Simulation Run]
    SIM --> TERM{Terminal\nstate?}

    TERM -->|Max drawdown| SAMPLER
    TERM -->|Daily loss limit| SAMPLER
    TERM -->|Window end| SAMPLER
    TERM -->|Agent action| SAMPLER
```

**Episode sampling strategy:**

| Parameter | Specification |
|-----------|--------------|
| Episode length | 252 bars (configurable; ~1 trading day at 1m bars) |
| Sampling method | Uniform random from training split |
| Regime diversity | Stratified sampling across volatility regimes |
| Starting account size | Randomized ±20% around baseline (curriculum randomization) |
| Starting position | Always flat (no inherited positions) |
| Train / validation split | 70% train / 15% validation / 15% held-out OOS — split by time, never shuffle |

**Terminal conditions (episode ends immediately):**
- Maximum drawdown breached
- Daily loss limit breached
- End of episode window reached
- Agent explicitly exits all positions and signals done (optional)

---

## Simulation Fidelity Calibration

The simulation must be regularly calibrated against live execution data to close the realism gap.

| Component | Calibration method | Frequency |
|-----------|-------------------|-----------|
| Slippage model | Compare simulated vs actual fills | Weekly |
| Commission rates | Verify against broker statements | Monthly |
| Spread model | Compare simulated spread to live bid-ask | Daily |
| Latency model | Measure round-trip time to exchange | Weekly |
| Rejection rate | Compare simulated rejections to live | Monthly |
