# Search Query Optimization Patterns

Use these templates to maximize the signal-to-noise ratio of research tools.

## Axis 1: Academic (ArXiv)
Focus on math, architecture, and theoretical proofs.

| Query Pattern | Example |
| :--- | :--- |
| **Foundational Algorithm** | `ti:"Proximal Policy Optimization" AND abs:"clipping"` |
| **Market Specific** | `abs:"reinforcement learning" AND abs:"market microstructure" AND abs:"limit order"` |
| **Hardware Performance** | `abs:"GPU acceleration" AND abs:"asynchronous RL" AND NOT abs:"survey"` |

## Axis 2: Engineering (Web & Context7)
Focus on API usage, library integration, and hardware setup.

| Query Pattern | Example |
| :--- | :--- |
| **API Debugging** | `site:github.com "torchrl" "ParallelEnv" "RuntimeError: multiprocessing"` |
| **Hardware Setup** | `"ROCm" "PyTorch" "HIP_VISIBLE_DEVICES" "docker-compose"` |
| **Library Comparison** | `"TorchRL" vs "Ray Rllib" performance benchmark "2025"` |

## Axis 3: Library Specs (Context7)
Focus on the "How-To" of specific functions.

| Library | Query |
| :--- | :--- |
| **TorchRL** | `how to implement GAE advantage in a custom training loop` |
| **NautilusTrader** | `how to register multiple actors to a single TradingNode` |
| **PyTorch** | `torch.multiprocessing share_memory_ versus share_memory_()` |

## Verification Checklist
- [ ] Is the ArXiv paper from the last 3 years?
- [ ] Is the GitHub issue thread "Closed" or "Resolved"?
- [ ] Does the library documentation match our pinned version (e.g. `gymnasium==0.29.1`)?
