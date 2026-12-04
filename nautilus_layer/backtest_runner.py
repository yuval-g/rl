import logging
from pathlib import Path
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.model.identifiers import TraderId, Venue, InstrumentId
from nautilus_trader.model.enums import OmsType, AccountType
from nautilus_trader.model.objects import Money
from nautilus_trader.model.currencies import USDT
from nautilus_trader.persistence.catalog import ParquetDataCatalog

def run_backtest_session(config: dict, actors: list):
    """
    Initializes the BacktestEngine and registers the swarm actors.
    """
    logger = logging.getLogger("BacktestRunner")
    logger.info("Initializing BacktestEngine...")

    engine = BacktestEngine(config=BacktestEngineConfig(
        trader_id=TraderId("TRAINER-BACKTEST-001"),
    ))

    # Add Venue
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.HEDGING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(config["swarm"]["initial_cash"], USDT)],
    )

    # Load data from catalog
    catalog_path = "/app/data/catalog"
    if Path(catalog_path).exists():
        catalog = ParquetDataCatalog(catalog_path)
        # symbols = config["binance"]["symbols"]
        # for symbol in symbols:
        #     bars = catalog.bars(...)
        #     engine.add_data(bars)
    else:
        logger.warning(f"Catalog not found at {catalog_path}. Engine started without data.")

    # Register Swarm
    for actor in actors:
        engine.add_actor(actor)

    logger.info(f"Registered {len(actors)} actors to BacktestEngine.")
    return engine
