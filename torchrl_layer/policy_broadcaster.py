import torch

class PolicyBroadcaster:
    """
    Handles pushing the updated policy state_dict to all ParallelEnv workers.
    """
    def __init__(self, parallel_env):
        self.parallel_env = parallel_env

    def broadcast(self, state_dict: dict) -> None:
        """
        Push updated state_dict to all workers.
        Note: In our TCP architecture, the 'workers' are actually the 
        main process NautilusActors. We need to send the weights back 
        through the TCP bridge or save to a shared volume.
        
        The design docs (docs/05) say: "PolicyBroadcaster state_dict → all 1500 workers".
        With TCP, we send theta back via the same socket.
        """
        # For POC, let's assume we save to /app/checkpoints/model_weights.pth
        # and the actors reload it. 
        # But a direct push over TCP is better for low latency.
        pass

def save_checkpoint(model, normaliser_state, path: str):
    checkpoint = {
        "model": model.state_dict(),
        "normaliser": normaliser_state
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")
