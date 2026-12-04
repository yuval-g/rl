import os
import asyncio
import logging
import yaml
from dotenv import load_dotenv
from nautilus_trader.config import ActorConfig
from nautilus_layer.live_runner import build_trading_node
from nautilus_layer.actor import NautilusActor

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("WebsocketTest")

async def main():
    load_dotenv()
    # 1. Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Force paper mode for safety
    config["project"]["mode"] = "paper"
    
    # 2. Create one test actor
    symbol = config["binance"]["symbols"][0]
    actor = NautilusActor(
        symbol=symbol,
        agent_id=999,
        seed=0,
        config=ActorConfig(component_id="TEST-WEBSOCKET-ACTOR"),
        warmup_bars=1 # Immediate push for testing
    )
    
    # 3. Build TradingNode
    logger.info(f"Connecting to Binance WebSocket for {symbol} (Paper mode)...")
    try:
        node = build_trading_node(config, [actor])
    except Exception as e:
        logger.error(f"Failed to build trading node: {e}")
        return

    # 4. Start the node
    # Since node.run() is blocking, we use node.run_async()
    logger.info("Starting TradingNode...")
    node_task = asyncio.create_task(node.run_async())
    
    # 5. Monitor for bars
    logger.info("Waiting for bars (this may take up to 1 minute)...")
    
    # We override on_bar temporarily to log the receipt
    original_on_bar = actor.on_bar
    bar_received = asyncio.Event()
    
    def test_on_bar(bar):
        logger.info(f"✅ RECEIVED BAR: {bar.bar_type.instrument_id} {bar.close} at {bar.ts_event}")
        bar_received.set()
        original_on_bar(bar)
        
    actor.on_bar = test_on_bar
    
    try:
        # Wait for 2 minutes max
        await asyncio.wait_for(bar_received.wait(), timeout=120.0)
        logger.info("Websocket connectivity test successful!")
    except asyncio.TimeoutError:
        logger.error("Timed out waiting for bar. Check network/API keys.")
    finally:
        logger.info("Stopping TradingNode...")
        await node.stop_async()
        await node_task
        node.dispose()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
