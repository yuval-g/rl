import pytest
from unittest.mock import MagicMock, patch
from nautilus_layer.live_runner import build_trading_node
from nautilus_trader.live.node import TradingNode

@pytest.fixture
def mock_config():
    return {
        "binance": {
            "testnet": True,
            "symbols": ["BTCUSDT-PERP"]
        },
        "bridge": {
            "port": 5000
        }
    }

@pytest.mark.asyncio
async def test_build_trading_node_initialization(mock_config):
    # TradingNode requires an event loop
    mock_actor = MagicMock(agent_id=0)
    mock_actor.is_running = False
    mock_actor.is_disposed = False
    actors = [mock_actor]
    with patch.dict("os.environ", {"BINANCE_API_KEY": "fake_key", "BINANCE_API_SECRET": "fake_secret"}):
        node = build_trading_node(mock_config, actors)
        assert isinstance(node, TradingNode)
        # Check if Binance client is in data_clients (using private _config for verification)
        assert "BINANCE" in node._config.data_clients
        assert "BINANCE" in node._config.exec_clients
