# 07 — Data Flow

> Backtest warm-start sequence, live training sequence, and Binance rate-limit analysis.

---

## Backtest warm-start data flow

```mermaid
sequenceDiagram
    participant CAT as ParquetDataCatalog\n(local volume)
    participant BE as BacktestEngine\n(rl-env container)
    participant ACT as 1500 × NautilusActor
    participant GYM as 1500 × TradingGymnasiumEnv
    participant COL as SyncDataCollector\n(rl-trainer container)
    participant RB as ReplayBuffer\n(CPU RAM)
    participant LRN as PPO Learner\n(ROCm GPU)
    participant CKPT as checkpoints volume

    CAT->>BE: load_data(bars) — all 50 symbols
    note over BE: Runs at max CPU speed\nYears of bars in hours

    loop Every simulated bar close
        BE->>ACT: on_bar(bar) × 1500
        ACT->>ACT: build_observation() via FeatureBuilder
        ACT->>GYM: push_obs() via UDS
        COL->>GYM: step(action) × 1500 — policy forward pass
        GYM->>ACT: submit_order(action)
        ACT->>BE: ExecutionEngine → simulated fill
        BE->>ACT: on_order_filled(event)
        ACT->>GYM: push_obs()
        GYM->>COL: return (obs, reward, done, info) × 1500
        COL->>RB: extend(TensorDict[1500])
    end

    loop Synchronous PPO update
        RB->>LRN: sample minibatch [2048] → GPU
        LRN->>LRN: GAE → ClipPPOLoss → Adam
        LRN->>COL: broadcast updated θ to all workers
        LRN->>CKPT: save model_weights.pth every 600s
    end

    note over CKPT: Warm-start complete\nLoad weights in live mode
```

---

## Live training data flow (paper / testnet)

```mermaid
sequenceDiagram
    participant BIN as Binance\nWebSocket
    participant NT as TradingNode\n(rl-env container)
    participant ACT as 1500 × NautilusActor
    participant GYM as 1500 × TradingGymnasiumEnv
    participant COL as SyncDataCollector\n(rl-trainer)
    participant RB as ReplayBuffer
    participant LRN as PPO Learner (GPU)
    participant MLF as MLflow\n(mlflow container)

    loop Every 1-minute bar close
        BIN->>NT: kline_close WebSocket event
        NT->>NT: DataEngine aggregates bar
        NT->>ACT: on_bar(bar) broadcast × 1500

        par 1500 agents in parallel
            ACT->>ACT: build_observation()
            ACT->>GYM: push_obs() via UDS
            COL->>GYM: step(action)
            GYM->>ACT: submit_order(action)
            ACT->>NT: order → RiskEngine → ExecutionEngine
            NT->>ACT: on_order_filled(event)
            ACT->>GYM: push_obs()
            GYM->>COL: (obs, reward, done, info)
        end

        COL->>RB: extend(TensorDict[1500])
        note over RB: +1500 transitions per bar close
    end

    loop PPO Training Cycle (synchronous)
        RB->>LRN: sample 2048 → GPU
        LRN->>LRN: 4 PPO epochs
        LRN->>COL: broadcast θ
        LRN->>MLF: log_metrics() HTTP
        LRN->>LRN: maybe checkpoint
    end
```

---

## Binance API rate limit analysis

```mermaid
graph TD
    subgraph LIMITS["Binance USDT Futures limits (per API key)"]
        ORD["Order submit rate\n1200 orders / minute\n= 300 orders / 10 seconds"]
        WS["WebSocket connections\n≤ 300 streams per connection\nMultiple connections allowed"]
        REQ["REST request weight\n2400 weight / minute"]
    end
    subgraph PLATFORM["Platform order generation (1-min bars)"]
        ALL["All 1500 agents trade every bar\n→ 1500 orders/min\n❌ 125% of limit"]
        GATE["Position-change gating\n(|Δpos| < 0.01 → no order)\nExpected: 30–50% of agents change position\n→ 450–750 orders/min\n✅ 37–62% of limit"]
        PAPER["Paper mode (phase 2)\n0 real orders\n✅ No limit applies"]
    end
    ORD --> ALL
    ORD --> GATE
```

### Rate limit scenarios

| Scenario | Orders/min | vs. limit (1200/min) | Status | Mitigation |
|---------|-----------|---------------------|--------|-----------|
| All 1500 agents trade every bar | 1500 | 125% | ❌ Exceeds | Position-change gating required |
| 50% trade per bar (learned policies) | 750 | 63% | ✅ Safe | Natural result of any non-trivial policy |
| 30% trade per bar (gating active) | 450 | 37% | ✅ Safe headroom | Gating threshold `|Δpos| < 0.01` |
| Phase 2 paper mode | 0 | 0% | ✅ N/A | Simulated fills, no API calls |
| Phase 3 testnet (NautilusTrader limit) | ≤ 250/10s | ≤ 83% | ✅ Conservative | `max_order_submit_rate="250/00:00:10"` in `LiveRiskEngineConfig` |

### Position-change gating (primary mitigation)

```python
def _action_to_order(self, action) -> Order | None:
    target = self._decode_action(action)     # → float ∈ [−1, 1]
    delta  = target - self._position

    # Gate: only submit if position change is meaningful
    if abs(delta) < 0.01:                    # < 1% position change → skip
        return None                          # saves rate limit quota; no order submitted

    # Proceed with order submission
    ...
```

---

## Buffer fill rate

```mermaid
xychart-beta
    title "Replay buffer fill over time (backtest warm-start, 1-min bars)"
    x-axis ["0h", "1h", "2h", "4h", "8h", "16h", "24h"]
    y-axis "Buffer fill (K transitions)" 0 --> 500
    line [0, 90, 180, 360, 500, 500, 500]
```

> At 1500 agents × 1500 bar closes/hour (backtest runs faster than real time), the buffer fills to capacity (500K transitions) in approximately 5.5 hours of wall-clock time, assuming backtest runs at ~5× real-time speed. The buffer will fill much faster in practice as `BacktestEngine` runs at max CPU speed, potentially completing years of data in a few hours.

---

## Data catalog build sequence

```mermaid
sequenceDiagram
    participant OPS as Operator
    participant CAT as data-catalog container
    participant BIN as Binance REST API
    participant VOL as catalog_data volume

    OPS->>CAT: podman-compose run --rm data-catalog
    CAT->>CAT: read config.yaml (symbols, bar_interval, date range)

    loop For each symbol in config (50 symbols)
        CAT->>BIN: GET /fapi/v1/klines?symbol=X&interval=1m&limit=1000
        BIN-->>CAT: kline batch (max 1000 bars per request)
        CAT->>CAT: convert to NautilusTrader Bar objects
        CAT->>CAT: rate-limit: 1200 weight/min (each klines call = 2 weight)
        note over CAT: Loop until all historical bars downloaded
    end

    CAT->>VOL: write_data(bars) → ParquetDataCatalog
    CAT->>CAT: verify catalog: catalog.bars([...]) → assert len > 0
    CAT-->>OPS: exit 0 — catalog ready
```
