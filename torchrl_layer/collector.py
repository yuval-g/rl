import torch
from torchrl.envs import GymWrapper, ParallelEnv
from torchrl.collectors import SyncDataCollector
from functools import partial

from env_layer.trading_gym_env import TradingGymnasiumEnv

def make_env(agent_id: int, obs_dim: int, host: str, port: int):
    """
    Factory function to create a wrapped environment for a ParallelEnv worker.
    """
    env = TradingGymnasiumEnv(
        agent_id=agent_id,
        obs_dim=obs_dim,
        host=host,
        port=port
    )
    # We use device="cpu" for collection; tensors are moved to GPU in the learner loop.
    return GymWrapper(env, device="cpu")

def build_collector(config: dict, policy_module):
    """
    Constructs the SyncDataCollector driven by a ParallelEnv.
    """
    n_symbols = config["swarm"]["n_symbols"]
    seeds_per_symbol = config["swarm"]["seeds_per_symbol"]
    total_agents = n_symbols * seeds_per_symbol
    
    # Create environment creation functions for each worker
    create_env_fns = [
        partial(
            make_env, 
            agent_id=i, 
            obs_dim=config["env"]["feature_dim"] + 6, 
            host=config["bridge"]["host"], 
            port=config["bridge"]["port"]
        )
        for i in range(total_agents)
    ]

    # Initialize ParallelEnv
    # batch_size=[total_agents] means each step() returns a batch of that size.
    parallel_env = ParallelEnv(
        num_workers=total_agents,
        create_env_fn=create_env_fns,
        serial_at_it=False, # Use subprocesses
    )

    # Initialize SyncDataCollector
    collector = SyncDataCollector(
        create_env_fn=parallel_env,
        policy=policy_module,
        frames_per_batch=config["torchrl"]["frames_per_batch"],
        total_frames=-1, # Run indefinitely
        device="cpu",
        storing_device="cpu",
    )

    return collector
