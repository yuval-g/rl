# Layer 5 — Deployment and Account Management

## Responsibility

Translates the trained policy's signals into real broker orders, enforces live risk constraints, maintains the authoritative account ledger, and closes the feedback loop back to the historical data store.

---

## Deployment Architecture

```mermaid
graph TD
    POLICY[Live Policy\nfrozen checkpoint θ*]
    OBS_B[Observation Builder\nidentical to training]
    FEAT[Feature Engineering\nlive feed]

    FEAT --> OBS_B
    OBS_B --> POLICY

    POLICY --> SIG[Action Signal\ndirection + size]

    SIG --> LRM[Live Risk Monitor\nhard limit check]

    LRM -->|Approved| EE[Execution Engine]
    LRM -->|Blocked| LOG_BLOCK[Log + Alert]

    EE --> BROKER[Broker API\nsmart order routing]
    BROKER --> FILLS[Fill Confirmations]

    FILLS --> AM[Account Manager\nledger update]
    AM --> OBS_B

    AM --> OBS_STACK[Observability Stack]
    EE --> OBS_STACK
    LRM --> OBS_STACK
    OBS_STACK --> HIST[Historical Store\nclosed-loop feedback]
```

---

## Subsystem Specifications

### Execution Engine

Translates the policy's action signal into broker orders. Must be **strictly decoupled** from the policy — the policy sees the world with at least a one-step lag.

```mermaid
graph TD
    SIG[Action Signal\ndirection + target size]

    SIG --> DELTA[Position Delta Calculator\ntarget − current = order qty]
    DELTA --> SOR[Smart Order Router]

    subgraph SOR["Smart Order Router"]
        TYPE[Order Type Selector\nMKT vs LMT]
        SPLIT[Order Splitter\nlarge orders → child orders]
        TIMING[Timing Logic\nopen / close auctions, avoid events]
    end

    TYPE --> ADAPTER[Broker Adapter\nnormalized API layer]
    SPLIT --> ADAPTER
    TIMING --> ADAPTER

    ADAPTER --> B1[Broker A]
    ADAPTER --> B2[Broker B]

    B1 --> CONFIRM[Fill Confirmation Loop]
    B2 --> CONFIRM

    CONFIRM --> IDEM[Idempotency Guard\ndedup by client order ID]
    IDEM --> AM[Account Manager]
```

**Order execution principles:**

| Principle | Description |
|-----------|-------------|
| Idempotency | Every order has a deterministic client order ID; resubmission is safe |
| Fill timeout | If no fill confirmation within N seconds, query broker state before resubmitting |
| Partial fill handling | Treat partial fills as complete for accounting; remainder is a new order decision |
| Market hours awareness | No orders submitted outside regular market hours unless explicitly configured |
| Volatility gating | Execution paused during circuit-breaker events or extreme volatility |

**Broker adapter interface** (normalized across brokers):

| Operation | Description |
|-----------|-------------|
| `submit_order(symbol, side, qty, type, price)` | Submit order; returns client order ID |
| `cancel_order(client_order_id)` | Cancel pending order |
| `get_order_status(client_order_id)` | Query current fill status |
| `get_positions()` | Reconciliation query |
| `get_account()` | Cash, margin, buying power |

---

### Live Risk Monitor

A real-time shadow of the simulation's Risk Guard, operating on live positions. It can override or halt the Execution Engine. **This is the kill switch.**

```mermaid
graph LR
    AM_STATE[Live Account State\nfrom Account Manager]

    AM_STATE --> C1{Drawdown\nexceeds limit?}
    AM_STATE --> C2{Gross exposure\nexceeds limit?}
    AM_STATE --> C3{Daily loss\nexceeds limit?}
    AM_STATE --> C4{Single position\nexceeds limit?}
    AM_STATE --> C5{Anomalous\norder rate?}

    C1 -->|Yes| HALT[Halt execution\nClose all positions\nAlert]
    C2 -->|Yes| REDUCE[Reduce exposure\nBlock new orders]
    C3 -->|Yes| HALT
    C4 -->|Yes| BLOCK[Block this action]
    C5 -->|Yes| HALT

    C1 -->|No| OK[Pass through]
    C2 -->|No| OK
    C3 -->|No| OK
    C4 -->|No| OK
    C5 -->|No| OK
```

**Live risk limits vs simulation limits:**

Live limits should be **more conservative** than simulation limits to account for live market conditions, execution uncertainty, and model drift.

| Constraint | Simulation | Live |
|-----------|------------|------|
| Max drawdown | 20% | 12% |
| Max gross exposure | 150% | 100% |
| Daily loss limit | 5% | 3% |
| Max single position | 10% | 7% |

**Circuit breaker conditions (immediate halt, all positions closed):**
- Broker connection lost for > 30 seconds
- Account state irreconcilable with broker statement
- Anomalous order rate (> N orders per minute, indicating a loop)
- Manual override from operations team

---

### Account Manager

The authoritative source of truth for live account state. Must reconcile with broker statements and trigger alerts on discrepancies.

```mermaid
graph TD
    FILLS[Fill Confirmations\nfrom Execution Engine]
    BROKER_STMT[Broker Statement\nperiodic reconciliation]

    FILLS --> LEDGER[Position Ledger\nper symbol: units, avg cost, PnL]
    BROKER_STMT --> RECON[Reconciliation Engine]
    LEDGER --> RECON

    RECON --> MATCH{Within\ntolerance?}
    MATCH -->|Yes| UPDATE[Update internal state]
    MATCH -->|No| ALERT[Alert + Halt\nmanual review required]

    LEDGER --> OBS_B[Observation Builder\naccount state injection]
    LEDGER --> LRM[Live Risk Monitor\nstate feed]
    LEDGER --> OBS_STACK[Observability Stack]
```

**Ledger fields per position:**

| Field | Description |
|-------|-------------|
| `symbol` | Instrument identifier |
| `units` | Signed quantity (positive = long, negative = short) |
| `avg_cost` | Volume-weighted average fill price |
| `unrealized_pnl` | Mark-to-market against last price |
| `realized_pnl` | Cumulative from closed portions |
| `last_updated` | Timestamp of last fill or mark |

**Reconciliation schedule:**

| Frequency | Action |
|-----------|--------|
| Every fill | Immediate internal ledger update |
| Every 60 seconds | Query broker position API and compare |
| End of day | Full statement reconciliation |
| Manual trigger | Available to operations at any time |

---

### Observability Stack

Captures everything that happens in the live system. Feeds back into the historical store to close the training loop.

```mermaid
graph LR
    subgraph SOURCES["Event Sources"]
        EE_EV[Execution events\norders, fills, rejections]
        RM_EV[Risk events\nlimit checks, halts]
        POL_EV[Policy events\ninference, action signals]
        AM_EV[Account events\nPnL, position changes]
    end

    subgraph OBS["Observability Stack"]
        TS[Time-Series Metrics\nPrometheus / InfluxDB]
        JOURNAL[Trade Journal\nimmutable event log]
        ALERT[Alert Manager\nPagerDuty / Slack]
        DASH[Dashboard\nGrafana]
    end

    EE_EV --> TS
    RM_EV --> TS
    POL_EV --> TS
    AM_EV --> TS

    EE_EV --> JOURNAL
    RM_EV --> JOURNAL
    POL_EV --> JOURNAL
    AM_EV --> JOURNAL

    TS --> ALERT
    TS --> DASH

    JOURNAL --> HIST[Historical Store\ntraining feedback loop]
```

**Key metrics tracked in real-time:**

| Metric | Alert threshold |
|--------|----------------|
| Cumulative daily PnL | < −3% (daily loss limit) |
| Current drawdown | > 10% (warning), > 12% (halt) |
| Orders per minute | > 20 (anomaly check) |
| Fill rate | < 90% (execution quality degraded) |
| Observation builder latency | > 50ms (data pipeline lag) |
| Policy inference latency | > 10ms (bottleneck) |
| Broker API latency | > 500ms (execution risk) |

**Trade journal schema** (immutable, append-only):

Every event written to the journal includes: `event_id`, `timestamp_ns`, `event_type`, `symbol`, `payload` (JSON), `policy_version`, `account_snapshot`.

This enables exact post-mortem replay of any trading session and provides richer training data for future policy iterations.

---

## Deployment Lifecycle

```mermaid
graph LR
    TRAIN[Training\nLayer 4] -->|Checkpoint passes eval| PAPER[Paper Trading\nsimulated fills, real prices]

    PAPER -->|2 weeks, meets criteria| PILOT[Pilot Live\nsmall capital, reduced limits]

    PILOT -->|4 weeks, meets criteria| FULL[Full Deployment\nnormal limits]

    FULL -->|Degradation detected| ROLLBACK[Rollback to\nprevious checkpoint]

    ROLLBACK --> TRAIN
    FULL -->|New checkpoint promoted| FULL
```

**Paper trading promotion criteria:**
- Sharpe > 0.8 over 2-week paper period
- No circuit breaker events
- Fill simulation realistic (< 10% divergence from live fill estimates)

**Pilot live promotion criteria:**
- Sharpe > 0.8 over 4-week live period
- Max drawdown < 8%
- No anomalous order events
- Reconciliation clean throughout

**Rollback triggers:**
- Live Sharpe degrades > 30% from paper benchmark over rolling 10-day window
- Any unresolvable reconciliation discrepancy
- Circuit breaker triggered more than once in a week
- Manual decision by operations team
