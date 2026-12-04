import os
import argparse
import asyncio
import logging
import yaml
import threading
from dotenv import load_dotenv

from nautilus_layer.nautilus_server import start_nautilus_server
from nautilus_layer.backtest_runner import run_backtest_session
from nautilus_layer.live_runner import run_live_session
from nautilus_layer.swarm_builder import build_swarm

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

async def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="RL Trading Platform Entry Point")
    parser.add_argument("--mode", type=str, default="backtest", choices=["backtest", "paper", "testnet"])
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("Main")

    # 1. Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    config["project"]["mode"] = args.mode
    logger.info(f"Starting in {args.mode} mode...")

    # 2. Build Swarm
    actors = build_swarm(config)

    # 3. Initialize Nautilus Engine
    if args.mode == "backtest":
        engine = run_backtest_session(config, actors)
    else:
        engine = run_live_session(config, actors)

    # 4. Start TCP Server
    server_task = asyncio.create_task(
        start_nautilus_server(actors, host="0.0.0.0", port=config["bridge"]["port"])
    )

    # 5. Start Nautilus Engine in a separate thread
    def engine_thread():
        logger.info(f"Nautilus Engine thread starting ({args.mode})...")
        engine.run()
        logger.info("Nautilus Engine thread finished.")

    nt_thread = threading.Thread(target=engine_thread, daemon=True)
    nt_thread.start()

    # 6. Keep the main loop alive
    try:
        await server_task
    except asyncio.CancelledError:
        logger.info("Main loop cancelled.")
    finally:
        logger.info("Shutting down...")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
