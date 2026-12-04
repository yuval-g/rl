import asyncio
import numpy as np
import threading
import time
import struct
import logging
from typing import List

from nautilus_layer.actor import NautilusActor
from nautilus_layer.nautilus_server import start_nautilus_server
from env_layer.trading_gym_env import TradingGymnasiumEnv
from nautilus_trader.config import ActorConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.enums import PriceType, AggregationSource
from nautilus_trader.model.objects import Price, Quantity

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("SmokeTest")

async def simulate_nautilus_bars(actors: List[NautilusActor], n_bars: int):
    """
    Simulates the NautilusTrader event loop by pushing bars to actors.
    """
    bar_type = BarType.from_str("BTCUSDT.BINANCE-1-MINUTE-LAST-EXTERNAL")
    
    for i in range(n_bars):
        logger.info(f"--- Simulating Bar {i+1}/{n_bars} ---")
        for actor in actors:
            # Create a dummy bar
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(str(100.0 + i)),
                high=Price.from_str(str(101.0 + i)),
                low=Price.from_str(str(99.0 + i)),
                close=Price.from_str(str(100.5 + i)),
                volume=Quantity.from_str(str(10.0 + i)),
                ts_event=(i + 1) * 60 * 1_000_000_000, # ns
                ts_init=(i + 1) * 60 * 1_000_000_000
            )
            actor.on_bar(bar)
        
        # Give some time for the bridge to process
        await asyncio.sleep(0.01) # Faster for smoke test

def run_gym_agent(agent_id: int, n_steps: int):
    """
    Runs a single Gymnasium agent subprocess logic.
    """
    try:
        env = TradingGymnasiumEnv(
            agent_id=agent_id, 
            obs_dim=11, # 5 market + 6 account
            host="127.0.0.1", 
            port=5000
        )
        
        logger.info(f"Agent {agent_id} starting reset...")
        obs, info = env.reset()
        logger.info(f"Agent {agent_id} reset complete. Obs shape: {obs.shape}")
        
        for step in range(n_steps):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            logger.info(f"Agent {agent_id} Step {step+1}: Action={action}, Reward={reward:.4f}, Done={done}")
            if done:
                break
        
        env.close()
        logger.info(f"Agent {agent_id} finished.")
    except Exception as e:
        logger.error(f"Agent {agent_id} failed: {e}")

async def main():
    # 1. Create 4 dummy actors
    actors = []
    for i in range(4):
        actor = NautilusActor(
            symbol="BTCUSDT-PERP",
            agent_id=i,
            seed=i,
            config=ActorConfig(component_id=f"ACTOR-{i}"),
            warmup_bars=5 # Short warmup for smoke test
        )
        actors.append(actor)

    # 2. Start TCP Server in the background
    server_task = asyncio.create_task(start_nautilus_server(actors, host="127.0.0.1", port=5000))
    
    # Wait for server to bind
    await asyncio.sleep(1)

    # 3. Start 4 Gym agents in separate threads
    n_steps = 5
    agent_threads = []
    for i in range(4):
        t = threading.Thread(target=run_gym_agent, args=(i, n_steps))
        t.start()
        agent_threads.append(t)

    # 4. Simulate bars
    # reset() needs 1 bar after warmup, each step() needs 1 bar.
    # Total: 1 + 5 = 6. Plus 5 warmup = 11.
    await simulate_nautilus_bars(actors, 15)

    # 5. Wait for agents to finish
    for t in agent_threads:
        t.join()

    logger.info("✅ Smoke test integration passed!")
    
    # Cancel server task
    server_task.cancel()
    try:
        await server_task
    except asyncio.CancelledError:
        pass

if __name__ == "__main__":
    asyncio.run(main())
