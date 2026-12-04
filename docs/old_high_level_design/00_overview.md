# RL-Based Quantitative Trading Platform — High-Level Design

## Overview

This document describes the high-level architecture of a reinforcement learning platform designed to learn and fully manage a trading account. The system trains a lean policy model by running large populations of parallel agents through a realistic market simulation, synchronizing them after each episode to evolve the policy iteratively.

The design is organized into five layers, each with a clean contract with the layers above and below it.

---

## System Layers

| Layer | Responsibility |
|-------|---------------|
| **Data Infrastructure** | Ingestion, storage, resampling, and distribution of market data |
| **Feature Engineering** | Transformation, normalization, and observation construction |
| **Simulation Environment** | Realistic market sim, portfolio accounting, risk enforcement, reward shaping |
| **Agent Training** | Distributed RL: parallel agents, gradient sync, policy evolution, evaluation |
| **Deployment & Account Management** | Live execution, real-time risk, account ledger, observability |

---

## Full Platform Architecture

```mermaid
graph TD
    subgraph L1["Layer 1 — Data Infrastructure"]
        TI[Tick Ingestor]
        HS[Historical Store]
        RE[Resampling Engine]
        DB[Data Bus / Pub-Sub]
        TI --> DB
        HS --> RE
        RE --> DB
    end

    subgraph L2["Layer 2 — Feature Engineering"]
        TP[Transform Pipeline]
        NM[Normalizer]
        OB[Observation Builder]
        FS[Feature Store]
        DB --> TP
        TP --> NM
        NM --> OB
        OB --> FS
    end

    subgraph L3["Layer 3 — Simulation Environment"]
        MS[Market Simulator]
        PE[Portfolio Engine]
        RG[Risk Guard]
        RS[Reward Shaper]
        EM[Episode Manager]
        FS --> MS
        MS --> PE
        PE --> RG
        RG --> RS
        EM --> MS
    end

    subgraph L4["Layer 4 — Agent Training"]
        AP[Agent Pool - N agents]
        SC[Sync Coordinator]
        PM[Policy Model]
        GA[Gradient Aggregator]
        EV[Eval Harness]
        PG[Promotion Gate]
        RS --> AP
        AP --> GA
        GA --> SC
        SC --> PM
        PM --> AP
        PM --> EV
        EV --> PG
    end

    subgraph L5["Layer 5 — Deployment"]
        EE[Execution Engine]
        LR[Live Risk Monitor]
        AM[Account Manager]
        OB2[Observability Stack]
        PG --> EE
        EE --> LR
        LR --> AM
        AM --> OB2
        OB2 --> HS
    end
```

---

## Key Cross-Cutting Principles

### Reproducibility
Every training run is seeded and fully reproducible. Data versions, feature pipeline versions, model weights, and environment configurations are all content-addressed and stored. Any past experiment can be re-run identically.

### Sim-to-Live Fidelity
The biggest structural risk is an overly optimistic simulation. Every component in Layer 3 must be continuously calibrated against live data. Fill models, slippage estimates, and latency assumptions are empirically derived and regularly updated.

### Lean Model Constraint
The policy backbone is deliberately constrained in size. A smaller model generalizes better with limited data, runs faster across many parallel agents, and is less prone to overfitting to historical noise.

### Stateless Policy Inference
The live policy is fully deterministic and stateless given an observation vector. All dynamic state (positions, PnL, regime estimates) lives in the account manager and is injected into the observation builder. The policy can be swapped without disrupting live positions.

### Feedback Loop
Live trading data flows back into the historical store, closing the loop. Post-mortem analysis of live trades can diagnose behavior and generate richer training scenarios.

---

## Document Index

| File | Content |
|------|---------|
| `00_overview.md` | This document — platform summary and full architecture |
| `01_data_infrastructure.md` | Layer 1: ingestion, storage, resampling, data bus |
| `02_feature_engineering.md` | Layer 2: transforms, normalization, observation space |
| `03_simulation_environment.md` | Layer 3: market sim, portfolio, risk, reward |
| `04_agent_training.md` | Layer 4: distributed RL, agent pool, sync, evaluation |
| `05_deployment.md` | Layer 5: execution, live risk, account management |
