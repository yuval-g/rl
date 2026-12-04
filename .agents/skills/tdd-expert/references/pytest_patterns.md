# Pytest Patterns for RL Platform

## Async Tests
Since the bridge and catalog builder use `asyncio`, use `pytest-asyncio` markers.

```python
import pytest

@pytest.mark.asyncio
async def test_my_async_function():
    result = await my_async_function()
    assert result is True
```

## Mocking Example (NautilusActor)
When testing the `TradingGymnasiumEnv`, mock the `NautilusActor` to avoid spinning up the Rust core.

```python
from unittest.mock import MagicMock
from env_layer.trading_gym_env import TradingGymnasiumEnv

def test_gym_env_reset():
    mock_actor = MagicMock()
    env = TradingGymnasiumEnv(agent_id=0, obs_dim=10, actor=mock_actor)
    
    # Mocking the TCP response if necessary
    # ...
```

## Data Ingestion Mocking (HTTPX)
Use `pytest-respx` or manual `httpx` mocking.

```python
import httpx
import respx
from data.catalog_builder import fetch_klines

@respx.mock
@pytest.mark.asyncio
async def test_fetch_klines():
    respx.get("https://fapi.binance.com/fapi/v1/klines").respond(json=[["data"]])
    async with httpx.AsyncClient() as client:
        result = await fetch_klines(client, "BTCUSDT-PERP", "1m")
        assert result == [["data"]]
```

## Parameterized Tests
Use `pytest.mark.parametrize` for testing multiple agent configurations.

```python
@pytest.mark.parametrize("agent_id,obs_dim", [(0, 10), (1, 20)])
def test_multiple_configs(agent_id, obs_dim):
    # ...
```
