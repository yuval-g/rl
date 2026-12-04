import os
import logging
from decimal import Decimal
from nautilus_trader.live.node import TradingNode, TradingNodeConfig
from nautilus_trader.adapters.binance import (
    BINANCE,
    BinanceAccountType,
    BinanceDataClientConfig,
    BinanceExecClientConfig,
    BinanceLiveDataClientFactory,
    BinanceLiveExecClientFactory,
)
from nautilus_trader.adapters.binance.common.enums import BinanceEnvironment
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.config import (
    LiveRiskEngineConfig, 
    CacheConfig, 
    DatabaseConfig,
    InstrumentProviderConfig,
)

def build_trading_node(config: dict, actors: list) -> TradingNode:
    """
    Configures and returns a NautilusTrader TradingNode for live/paper trading.
    """
    is_testnet = config["binance"]["testnet"]
    env = BinanceEnvironment.TESTNET if is_testnet else BinanceEnvironment.LIVE
    
    api_key = os.environ.get("BINANCE_API_KEY")
    api_secret = os.environ.get("BINANCE_API_SECRET")

    # Nautilus adapter fallback mapping for testnet
    if is_testnet and api_key and api_secret:
        os.environ["BINANCE_FUTURES_TESTNET_API_KEY"] = api_key
        os.environ["BINANCE_FUTURES_TESTNET_API_SECRET"] = api_secret

    node_config = TradingNodeConfig(
        trader_id=TraderId("TRAINER-LIVE-001"),
        data_clients={
            BINANCE: BinanceDataClientConfig(
                api_key=api_key,
                api_secret=api_secret,
                account_type=BinanceAccountType.USDT_FUTURES,
                environment=env,
                instrument_provider=InstrumentProviderConfig(
                    load_all=True,
                    filters={"symbols": tuple(config["binance"]["symbols"])}
                ),
            )
        },
        exec_clients={
            BINANCE: BinanceExecClientConfig(
                api_key=api_key,
                api_secret=api_secret,
                account_type=BinanceAccountType.USDT_FUTURES,
                environment=env,
                instrument_provider=InstrumentProviderConfig(load_all=True),
            )
        },
        risk_engine=LiveRiskEngineConfig(
            max_order_submit_rate="250/00:00:10",
            max_notional_per_order={},
        ),
        cache=CacheConfig(
            database=DatabaseConfig(
                type="redis",
                host="redis",
                port=6379,
            ) if os.environ.get("REDIS_URI") else None,
        )
    )

    node = TradingNode(config=node_config)

    # Register client factories
    node.add_data_client_factory(BINANCE, BinanceLiveDataClientFactory)
    node.add_exec_client_factory(BINANCE, BinanceLiveExecClientFactory)

    # Register all actors
    for actor in actors:
        node.trader.add_actor(actor)

    # Build the system kernel
    node.build()

    return node

def run_live_session(config: dict, actors: list) -> TradingNode:
    """
    Initializes and returns a TradingNode for a live/paper session.
    """
    logger = logging.getLogger("LiveRunner")
    logger.info(f"Initializing TradingNode for {config['project']['mode']} mode...")
    
    node = build_trading_node(config, actors)
    
    logger.info(f"TradingNode built with {len(actors)} actors.")
    return node
