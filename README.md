# RL Crypto Trading Platform

This project explores how to train reinforcement learning agents on crypto futures data. It uses NautilusTrader for market data, Gymnasium for the agent environment, and TorchRL to train with Proximal Policy Optimization (PPO).

**Work in progress.** The design target is 1,500 agents across 50 symbols. The default is four agents across two Binance futures symbols. See [config.yaml](config.yaml).

## What exists

- NautilusTrader actors that turn market bars into observations and calculate a reward from profit and loss. A TCP bridge connects the actors to Gymnasium environments.
- A Parquet catalog builder for recent Binance futures bars, a backtest engine setup, and a Binance data and execution client setup.
- A TorchRL PPO training loop with an actor-critic model and basic MLflow logging.
- Container definitions for the environment, trainer, and data catalog, plus scripts for checking the TCP bridge with synthetic bars, Binance WebSocket access, and ROCm GPU access.

## What is still missing

- **Historical training.** The catalog builder requests up to 1,000 recent bars per symbol. The backtest runner still needs to load instruments and bars into the engine so that replay can train a model.
- **Training resume.** A checkpoint helper exists. The trainer still needs to save the model and observation normalizer and load them to resume training.
- **Paper trading and order execution.** Paper and testnet modes share the same Binance runner. A separate simulated execution path and end-to-end order validation are still needed.
- **Setup and scale testing.** The example Compose file maps both MLflow and the TCP bridge to host port `5000`. The project still needs a repeatable setup guide, end-to-end training tests, and reproducible benchmarks at 1,500 agents.

See the [design docs](docs/README.md) for the planned architecture and roadmap.
