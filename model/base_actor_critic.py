import torch
import torch.nn as nn
from torchrl.modules import ProbabilisticActor, ValueOperator, TanhNormal
from torch.distributions import Categorical
from tensordict.nn import TensorDictModule

class MLPTrunk(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)

def build_actor_critic(obs_dim: int, action_dim: int, action_mode: str = "discrete"):
    """
    Constructs the actor and critic networks wrapped in TorchRL operators.
    """
    hidden_dim = 256
    trunk = MLPTrunk(obs_dim, hidden_dim)
    
    # 1. Actor Head
    if action_mode == "discrete":
        # Returns logits for Categorical distribution
        actor_net = nn.Sequential(
            trunk,
            nn.Linear(hidden_dim, action_dim)
        )
        actor_module = TensorDictModule(
            actor_net, in_keys=["observation"], out_keys=["logits"]
        )
        actor = ProbabilisticActor(
            module=actor_module,
            in_keys=["logits"],
            out_keys=["action"],
            distribution_class=Categorical,
            return_log_prob=True,
        )
    else:
        # Returns loc and scale for Normal distribution (clipped to TanhNormal)
        actor_net = nn.Sequential(
            trunk,
            nn.Linear(hidden_dim, 2 * action_dim) # loc and scale
        )
        actor_module = TensorDictModule(
            actor_net, in_keys=["observation"], out_keys=["loc_scale"]
        )
        # Note: In a real setup, we'd split loc and scale
        # For POC, let's keep it simple or assume discrete
        pass

    # 2. Critic Head
    critic_net = nn.Sequential(
        trunk,
        nn.Linear(hidden_dim, 1)
    )
    critic = ValueOperator(
        module=critic_net,
        in_keys=["observation"],
    )

    return actor, critic
