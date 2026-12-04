# Layer 1 — Data Infrastructure

## Responsibility

The data infrastructure layer is the foundation everything else depends on. It must be built for **correctness above all else** — silent data errors here corrupt every downstream component.

---

## Subsystem Map

```mermaid
graph LR
    subgraph Sources["External Sources"]
        EX[Exchange Feeds]
        BR[Broker APIs]
        AG[Aggregators\ne.g. Polygon, Databento]
    end

    subgraph Ingestor["Tick Ingestor"]
        NM[Normalizer]
        GD[Gap Detector]
        RC[Reconnect Handler]
    end

    subgraph Store["Historical Store"]
        RAW[Raw Tick Store\ncolumnar / immutable]
        OHLCV[OHLCV Cache\npre-aggregated bars]
    end

    subgraph Resamp["Resampling Engine"]
        TB[Time Bars]
        VB[Volume Bars]
        DB[Dollar Bars]
    end

    BUS[Data Bus\nPub/Sub Fanout]

    EX --> NM
    BR --> NM
    AG --> NM
    NM --> GD
    GD --> RC
    RC --> RAW
    RAW --> OHLCV
    RAW --> TB
    RAW --> VB
    RAW --> DB
    TB --> BUS
    VB --> BUS
    DB --> BUS
    OHLCV --> BUS
```

---

## Subsystem Specifications

### Tick Ingestor

Connects to one or more market data sources and normalizes raw ticks into a canonical format.

**Canonical tick schema:**

| Field | Type | Notes |
|-------|------|-------|
| `timestamp` | int64 (nanoseconds, UTC) | Monotonically increasing per symbol |
| `symbol` | string | Normalized across sources |
| `price` | decimal | Exact — never float |
| `volume` | decimal | |
| `side` | enum | BID / ASK / TRADE / UNKNOWN |
| `exchange` | string | Source exchange identifier |
| `sequence_id` | int64 | For gap detection |

**Required capabilities:**
- Feed failover with configurable priority ordering
- Reconnect with automatic gap detection and backfill request
- Duplicate tick deduplication by sequence ID
- Latency monitoring with alerting on feed degradation

---

### Historical Store

A columnar time-series database holding raw ticks and pre-aggregated OHLCV bars.

**Design requirements:**

- Append-only with immutable historical segments (training jobs always get the same data)
- Efficient range queries by symbol and time window
- Schema versioning with migration tooling
- Compression of cold data (>30 days)
- Separate hot path (last 7 days) for fast simulation access

**Technology options:**

| Option | Strengths | Trade-offs |
|--------|-----------|------------|
| TimescaleDB | SQL interface, mature | Operational overhead |
| InfluxDB | Purpose-built for time-series | Query language learning curve |
| Parquet on object storage | Cheap, portable, reproducible | No streaming, batch only |
| Arctic (Man Group) | Designed for quant workflows | Python-centric |

Recommended: **Parquet on object storage** for historical (>1 day), **TimescaleDB** for hot tick data.

---

### Resampling Engine

Produces multi-resolution bars on demand from raw ticks. Must be deterministic — identical tick input always produces identical bar output.

```mermaid
graph TD
    T[Raw Tick Stream]

    T --> TB["Time Bars\n1s / 5s / 1m / 5m / 1h / 1d"]
    T --> VB["Volume Bars\nFixed volume per bar"]
    T --> DB["Dollar Bars\nFixed notional per bar\n(recommended for RL training)"]
    T --> IB["Imbalance Bars\nOrder flow imbalance threshold"]

    TB --> OUT[Output: OHLCV + metadata]
    VB --> OUT
    DB --> OUT
    IB --> OUT
```

**Why dollar bars for RL training:**
Dollar bars sample at fixed notional turnover rather than fixed time intervals. This produces more statistically homogeneous bars, reducing the non-stationarity problem that makes time-bars difficult for neural networks to generalize across.

**Bar schema (all types):**

| Field | Description |
|-------|-------------|
| `open / high / low / close` | Price |
| `volume` | Total traded volume |
| `vwap` | Volume-weighted average price |
| `num_ticks` | Number of raw ticks in bar |
| `buy_volume` | Aggressor buy volume (for order flow) |
| `bar_type` | time / volume / dollar / imbalance |
| `bar_param` | The interval or threshold used |

---

### Data Bus

Pub/sub backbone that fans out data to all consumers.

```mermaid
graph LR
    RE[Resampling Engine] --> BUS[Data Bus]

    BUS --> FE[Feature Engineering\nLayer 2]
    BUS --> SIM1[Simulation Env 1]
    BUS --> SIM2[Simulation Env 2]
    BUS --> SIMN[Simulation Env N]
    BUS --> MON[Monitoring / Alerting]
    BUS --> LIVE[Live Execution\nLayer 5]
```

**Technology options:**

| Option | Strengths | Use case |
|--------|-----------|----------|
| Apache Kafka | Durable, replayable, high throughput | Production at scale |
| Redis Streams | Low latency, simpler ops | Development / single-node |
| ZeroMQ | Ultra-low latency | Intra-process / research |

**Critical requirement:** Consumers must be able to replay from any historical offset. This means the bus is not a pure queue — it must support durable, replayable log semantics (Kafka's model).

---

## Data Quality Requirements

| Check | Trigger | Action |
|-------|---------|--------|
| Gap detection | Missing sequence IDs | Request backfill; halt if unresolvable |
| Stale tick alert | No ticks for >N seconds during market hours | Page on-call |
| Price spike filter | Price move >X% in one tick | Flag, quarantine, manual review |
| Timestamp monotonicity | Out-of-order tick | Reorder within buffer window; discard if too old |
| Cross-source reconciliation | Price divergence >threshold between feeds | Alert; switch to primary |

---

## Operational Notes

- All raw data is retained indefinitely — storage is cheap; re-ingestion is expensive
- Production and research environments share the same historical store but different hot-path databases
- Data access is read-only for all consumers except the ingestor
- Schema changes require a version bump and a migration job, never in-place modification
