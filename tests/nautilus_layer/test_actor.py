import pytest
from unittest.mock import MagicMock, patch
from nautilus_layer.actor import NautilusActor
from nautilus_trader.config import ActorConfig
from nautilus_trader.model.data import BarType

@pytest.fixture
def actor_config():
    return ActorConfig(component_id="TEST-ACTOR")

def test_actor_on_start_subscription(actor_config):
    actor = NautilusActor(
        symbol="BTCUSDT-PERP",
        agent_id=0,
        seed=0,
        config=actor_config
    )
    actor.subscribe_bars = MagicMock()
    
    actor.on_start()
    
    # Check if subscribe_bars was called with the correct bar type
    actor.subscribe_bars.assert_called_once()
    args, _ = actor.subscribe_bars.call_args
    bar_type = args[0]
    assert isinstance(bar_type, BarType)
    assert str(bar_type.instrument_id) == "BTCUSDT-PERP.BINANCE"
    assert str(bar_type.spec) == "1-MINUTE-LAST"
