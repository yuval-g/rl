import pytest
from unittest.mock import MagicMock, patch, AsyncMock, mock_open
from main import main
import sys

@pytest.mark.asyncio
async def test_main_dispatch_to_live_runner():
    # Mock dependencies where they are used in main.py
    with patch("main.build_swarm") as mock_swarm, \
         patch("main.run_backtest_session") as mock_backtest, \
         patch("main.build_trading_node") as mock_live, \
         patch("main.start_nautilus_server", new_callable=AsyncMock) as mock_server, \
         patch("main.threading.Thread") as mock_thread, \
         patch("main.argparse.ArgumentParser.parse_args") as mock_args, \
         patch("main.open", mock_open(read_data="project:\n  mode: paper\nbridge:\n  port: 5000")):
        
        # Configure mocks
        mock_args.return_value = MagicMock(mode="paper", config="config.yaml")
        mock_swarm.return_value = [MagicMock(agent_id=0)]
        mock_live.return_value = MagicMock()
        
        # Run main
        await main()
        
        # Verify dispatch
        mock_swarm.assert_called_once()
        mock_live.assert_called_once()
        mock_backtest.assert_not_called()
        mock_server.assert_called_once()
        mock_thread.assert_called_once()
