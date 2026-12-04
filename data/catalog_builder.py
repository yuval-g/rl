import os
import yaml
import asyncio
import httpx
from dotenv import load_dotenv
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import PriceType, AggregationSource
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.persistence.catalog import ParquetDataCatalog

# Binance REST API for USDT Futures
BINANCE_BASE_URL = "https://fapi.binance.com/fapi/v1/klines"

async def fetch_klines(client, symbol, interval, start_time=None, limit=1000):
    params = {
        "symbol": symbol.replace("-", ""),  # BTCUSDT-PERP -> BTCUSDT
        "interval": interval,
        "limit": limit
    }
    if start_time:
        params["startTime"] = start_time
    
    response = await client.get(BINANCE_BASE_URL, params=params)
    if response.status_code != 200:
        print(f"Error fetching {symbol}: {response.text}")
        return []
    return response.json()

def json_to_bars(json_data, symbol, bar_type):
    bars = []
    for item in json_data:
        # Binance kline format: [ot, o, h, l, c, v, ct, qv, nt, tbv, tqv, i]
        bars.append(Bar(
            bar_type=bar_type,
            open=Price.from_str(item[1]),
            high=Price.from_str(item[2]),
            low=Price.from_str(item[3]),
            close=Price.from_str(item[4]),
            volume=Quantity.from_str(item[5]),
            ts_event=int(item[0]) * 1_000_000, # ms to ns
            ts_init=int(item[6]) * 1_000_000,
        ))
    return bars

async def build_catalog():
    load_dotenv()
    # 1. Load configuration
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    catalog_path = Path("/app/data/catalog")
    catalog_path.mkdir(parents=True, exist_ok=True)
    catalog = ParquetDataCatalog(str(catalog_path))

    symbols = config["binance"]["symbols"]
    # Map Binance intervals (1m, 5m, etc)
    interval_map = {"1-MINUTE": "1m", "5-MINUTE": "5m"}
    binance_interval = interval_map.get(config["binance"]["bar_interval"], "1m")
    
    print(f"Building catalog for {len(symbols)} symbols...")

    async with httpx.AsyncClient() as client:
        for symbol in symbols:
            # Construct Nautilus BarType
            bar_type = BarType.from_str(f"{symbol}.BINANCE-{config['binance']['bar_interval']}-LAST-EXTERNAL")

            print(f"Ingesting {symbol}...")
            
            # Fetch last 1000 bars (approx 16 hours at 1m)
            # For a real warm-start, we'd loop through start_time to get weeks of data.
            json_klines = await fetch_klines(client, symbol, binance_interval)
            
            if json_klines:
                bars = json_to_bars(json_klines, symbol, bar_type)
                catalog.write_data(bars)
                print(f"  Successfully wrote {len(bars)} bars to catalog.")
            
            # Simple rate limit mitigation
            await asyncio.sleep(0.5)

    print("\n✅ Catalog build complete. Data ready for Sprint 2.")

if __name__ == "__main__":
    asyncio.run(build_catalog())
