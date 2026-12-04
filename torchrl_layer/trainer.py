import torch
import yaml
import logging
import mlflow
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from torch.optim import Adam

from torchrl_layer.collector import build_collector
from torchrl_layer.replay_buffer import build_replay_buffer
from model.base_actor_critic import build_actor_critic

def run_training(config_path: str = "config.yaml"):
    # 1. Load configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("Trainer")

    device = torch.device(config["hardware"]["device"])
    logger.info(f"Using device: {device}")

    # 2. Build networks
    obs_dim = config["env"]["feature_dim"] + 6
    action_dim = 3 if config["env"]["action_mode"] == "discrete" else 1
    
    actor, critic = build_actor_critic(
        obs_dim=obs_dim, 
        action_dim=action_dim, 
        action_mode=config["env"]["action_mode"]
    )
    actor.to(device)
    critic.to(device)

    # 3. Build Collector & Buffer
    collector = build_collector(config, policy_module=actor)
    replay_buffer = build_replay_buffer(
        capacity=config["torchrl"]["replay_buffer_capacity"],
        batch_size=config["torchrl"]["minibatch_size"]
    )

    # 4. Build Loss & Optimizer
    loss_module = ClipPPOLoss(
        actor_network=actor,
        critic_network=critic,
        clip_epsilon=config["ppo"]["clip_epsilon"],
        entropy_coef=config["ppo"]["entropy_coef"],
        critic_coef=config["ppo"]["value_coef"],
        loss_critic_type="l2",
    )
    
    advantage_module = GAE(
        gamma=config["ppo"]["gamma"],
        lmbda=config["ppo"]["gae_lambda"],
        value_network=critic,
        average_gae=True,
    )

    optimizer = Adam(loss_module.parameters(), lr=config["ppo"]["learning_rate"])

    # 5. MLflow Setup
    mlflow.set_tracking_uri(config["observability"]["mlflow_tracking_uri"])
    mlflow.set_experiment(config["observability"]["mlflow_experiment_name"])

    logger.info("Starting training loop...")
    
    total_frames = 0
    with mlflow.start_run(run_name="ppo_run"):
        mlflow.log_params(config["ppo"])
        
        for tensordict_data in collector:
            # frames_per_batch = total_agents * config_frames
            current_frames = tensordict_data.numel()
            total_frames += current_frames
            
            # PPO update
            tensordict_data = tensordict_data.to(device)
            
            for _ in range(config["torchrl"]["ppo_epochs"]):
                # Compute advantage
                with torch.no_grad():
                    advantage_module(tensordict_data)
                
                replay_buffer.extend(tensordict_data.reshape(-1))
                
                for minibatch in replay_buffer:
                    loss_vals = loss_module(minibatch)
                    loss_value = (
                        loss_vals["loss_objective"] 
                        + loss_vals["loss_critic"] 
                        + loss_vals["loss_entropy"]
                    )
                    
                    optimizer.zero_grad()
                    loss_value.backward()
                    torch.nn.utils.clip_grad_norm_(
                        loss_module.parameters(), config["ppo"]["grad_clip"]
                    )
                    optimizer.step()

                replay_buffer.empty()

            # Sync weights to collector workers
            # In ParallelEnv, collector automatically uses updated policy if policy is same object
            # But we can force sync if needed: 
            # collector.update_policy_weights_()

            # Logging
            if total_frames % config["observability"]["metric_log_interval_steps"] == 0:
                logger.info(f"Frames: {total_frames}, Loss: {loss_value.item():.4f}")
                mlflow.log_metrics({
                    "loss": loss_value.item(),
                    "frames": total_frames
                }, step=total_frames)

if __name__ == "__main__":
    run_training()
