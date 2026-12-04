---
name: rl-trading-expert
description: Expert procedural guidance for the RL Crypto Trading Platform. Use when implementing or modifying NautilusTrader actors, the TCP environment bridge, TorchRL PPO training loops, or ROCm GPU-accelerated models.
---

# RL Trading Expert

## Overview

This skill codifies the architectural mandates and hard constraints for the 1500-agent RL trading platform. It ensures technical integrity across NautilusTrader, TorchRL, and ROCm.

## Core Mandates

1.  **Hardware Accuracy**: Always use `torch.device("cuda")` for AMD ROCm. Never use `"hip"` or `"rocm"`.
2.  **Environment Integrity**: Never upgrade `gymnasium` beyond `0.29.1`. Gymnasium 1.0 auto-reset corrupts TorchRL buffers.
3.  **Bridge Protocol**: Use the `NautilusServer` TCP bridge (Port 5000) for cross-process communication between `rl-env` and `rl-trainer`.
4.  **Training Consistency**: PPO updates MUST be synchronous. The collector must pause during learner updates to maintain on-policy correctness.
5.  **Checkpoint Completeness**: Always save and load the `RunningNormaliser` state with the model weights.

## Workflow Decision Tree

### 1. Modifying the Environment Bridge?
- **Reference**: See `docs/04_environment_layer.md`.
- **Constraint**: Must use TCP Port 5000 with `agent_id` multiplexing.
- **Performance**: High-throughput UDS/ZeroMQ migration is deferred to Sprint 4.

### 2. Implementing a NautilusActor?
- **Warmup**: Do not push observations until `config.env.warmup_bars` are processed.
- **Efficiency**: Keep `on_bar` callbacks non-blocking. Use `call_soon_threadsafe`.

### 3. Tuning PPO Training?
- **Synchronicity**: Ensure `replay_buffer.empty()` is called after gradient epochs.
- **Dtype**: Standardize on `float32`. `bfloat16` investigation is deferred.

## Detailed References

- **Hard Constraints**: See [references/hard_constraints.md](references/hard_constraints.md) for the full list of 14 mandates.
- **Layer Boundaries**: See [references/layer_boundaries.md](references/layer_boundaries.md) for ownership mapping.
