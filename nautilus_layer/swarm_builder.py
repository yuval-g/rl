import logging
from nautilus_trader.config import ActorConfig
from nautilus_layer.actor import NautilusActor

def build_swarm(config: dict) -> list:
    """
    Creates the grid of NautilusActors based on the unified configuration.
    """
    logger = logging.getLogger("SwarmBuilder")
    symbols = config["binance"]["symbols"]
    seeds_per_symbol = config["swarm"]["seeds_per_symbol"]
    warmup_bars = config["env"]["warmup_bars"]
    
    actors = []
    for s_idx, symbol in enumerate(symbols):
        for seed in range(seeds_per_symbol):
            agent_id = s_idx * seeds_per_symbol + seed
            actor = NautilusActor(
                symbol=symbol,
                agent_id=agent_id,
                seed=seed,
                config=ActorConfig(component_id=f"ACTOR-{agent_id:03d}"),
                warmup_bars=warmup_bars
            )
            actors.append(actor)
            
    logger.info(f"Swarm built with {len(actors)} actors.")
    return actors
