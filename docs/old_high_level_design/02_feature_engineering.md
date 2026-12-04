# Layer 2 — Feature Engineering

## Responsibility

Transforms raw market data into normalized state tensors that the agent can consume. All transforms must be **causal** (no look-ahead) and must produce **identical output** in both backtest and live modes. This layer is where most subtle bugs live.

---

## Pipeline Overview

```mermaid
graph LR
    BUS[Data Bus\nLayer 1]

    subgraph FE["Feature Engineering Layer"]
        TP[Transform Pipeline]
        NM[Normalizer]
        OB[Observation Builder]
        FS[Feature Store\nVersioned Cache]

        TP --> NM
        NM --> OB
        OB --> FS
    end

    BUS --> TP
    FS --> SIM[Simulation Environments\nLayer 3]
    FS --> LIVE[Live Policy\nLayer 5]
```

---

## Subsystem Specifications

### Transform Pipeline

Applies a configurable, ordered chain of transformations to raw bar data. Each transform is a **stateful streaming function** — it maintains internal state (e.g. a rolling window) and processes one bar at a time.

```mermaid
graph TD
    BAR[Raw Bar\nOHLCV + metadata]

    BAR --> TECH[Technical Indicators]
    BAR --> MICRO[Microstructure Features]
    BAR --> CROSS[Cross-Asset Features]
    BAR --> REGIME[Regime Features]

    TECH --> AGG[Feature Aggregator]
    MICRO --> AGG
    CROSS --> AGG
    REGIME --> AGG

    AGG --> RAW_VEC[Raw Feature Vector]
```

**Technical indicators (causal rolling computation):**

| Category | Features |
|----------|----------|
| Trend | EMA(8), EMA(21), EMA(55), MACD, ADX |
| Momentum | RSI(14), RSI(5), Rate-of-change |
| Volatility | ATR(14), Bollinger band width, Realized vol (rolling std of returns) |
| Volume | OBV, VWAP deviation, Volume ratio (bar vol / rolling avg) |
| Price structure | High-low range, body-to-wick ratio, bar return |

**Microstructure features** (from tick data, aggregated per bar):

| Feature | Description |
|---------|-------------|
| Bid-ask spread | Average spread over bar |
| Order flow imbalance | (buy\_vol - sell\_vol) / total\_vol |
| VWAP deviation | (close - vwap) / atr |
| Tick count | Number of ticks in bar |
| Trade size distribution | Mean and std of trade sizes |

**Regime features** (slow-moving context):

| Feature | Description |
|---------|-------------|
| Rolling Sharpe (252-bar) | Trend strength proxy |
| Realized correlation | With benchmark or related assets |
| Volatility regime | Current ATR relative to 1-year rolling ATR |
| Time features | Hour of day, day of week, days to expiry |

**Critical design rule:** Every transform must expose:
- A `fit(window)` method that computes initial state from a warm-up window
- An `update(bar)` method that advances state by one bar and returns features
- A `serialize() / deserialize()` method for state persistence

This guarantees identical behavior between a backtest (replay from stored state) and live deployment (state loaded from disk and advanced tick-by-tick).

---

### Normalizer

Scales raw features into a range suitable for neural network training. Operates in rolling fashion — statistics are computed over a trailing window, never over the full dataset (which would introduce look-ahead).

```mermaid
graph LR
    RAW[Raw Feature Vector]

    subgraph NORM["Normalizer"]
        STATS[Rolling Stats\nμ and σ per feature]
        ZSCORE[Z-Score Transform\nx' = clip\(x - μ\) / σ, -3, 3\)]
        PERSIST[State Serializer]
        STATS --> ZSCORE
        ZSCORE --> PERSIST
    end

    RAW --> STATS
    PERSIST --> OUT[Normalized Vector]
```

**Normalization strategy per feature type:**

| Feature type | Method | Window |
|-------------|--------|--------|
| Price-derived (returns, deviations) | Rolling z-score | 252 bars |
| Volume-derived | Rolling z-score | 252 bars |
| Bounded indicators (RSI 0-100) | Min-max to [-1, 1] | Fixed bounds |
| Time features | Fixed encoding | N/A |
| Account state (PnL, drawdown) | Clip + scale to [-1, 1] | Fixed bounds |

**Clipping at ±3σ is mandatory.** Financial time-series have fat tails. Without clipping, a single extreme event can produce a feature value that saturates the neural network's activations and corrupts the gradient update.

---

### Observation Builder

Assembles the normalized feature vectors and account state into the final state tensor delivered to the agent.

```mermaid
graph TD
    NF[Normalized Features\ncurrent bar]
    HIST[Feature History\nsliding window W bars]
    ACCT[Account State\nposition, PnL, drawdown, time-in-trade]
    META[Session Metadata\nmarket session, days-to-expiry]

    NF --> CONCAT
    HIST --> CONCAT
    ACCT --> CONCAT
    META --> CONCAT

    CONCAT[Concatenate] --> TENSOR[Observation Tensor\nshape: W × F + A]
```

**Observation tensor structure:**

| Component | Shape | Content |
|-----------|-------|---------|
| Market history window | `W × F` | Last W bars × F features per bar |
| Current bar | `1 × F` | Most recent bar features |
| Account state | `A` | Flat vector of account variables |
| Session metadata | `M` | Flat vector of context variables |

Recommended starting point: W=60 bars, F≈40 features. Flatten to a 1D vector for MLP input or keep 2D for transformer/LSTM input.

**Account state variables included in observation:**

| Variable | Normalization |
|----------|--------------|
| Current position (units) | Scaled by max position size |
| Unrealized PnL | Scaled by account size |
| Realized PnL this episode | Scaled by account size |
| Drawdown from peak | Already in [0, 1] |
| Time in current trade (bars) | Log-scaled |
| Number of trades this episode | Log-scaled |
| Remaining episode length | Fraction [0, 1] |

---

### Feature Store

Caches computed feature tensors to avoid recomputing identical features across training runs.

**Cache key:** `hash(symbol, timeframe, bar_range, pipeline_version)`

**Storage layout:**

```
feature_store/
  v{pipeline_version}/
    {symbol}/
      {timeframe}/
        {date_partition}.parquet
```

**Invalidation policy:** Any change to the transform pipeline or normalizer configuration increments the pipeline version, which invalidates all cached tensors for that configuration. Old versions are retained for reproducibility.

---

## Causal Correctness Checklist

Every transform added to the pipeline must pass this review:

| Check | Question |
|-------|----------|
| No future data | Does the transform use any data from bars after the current one? |
| Rolling state only | Are all statistics computed over a trailing window, never the full series? |
| Consistent warm-up | Does the transform declare a minimum warm-up period before it produces valid output? |
| Streaming compatible | Can the transform process one bar at a time in a live feed? |
| State serializable | Can the transform's internal state be saved and restored exactly? |

Transforms that fail any of these checks must not be used in the pipeline.
