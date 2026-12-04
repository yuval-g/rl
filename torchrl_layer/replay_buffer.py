from torchrl.data import ReplayBuffer, LazyTensorStorage, SamplerWithoutReplacement

def build_replay_buffer(capacity: int, batch_size: int):
    """
    Constructs a replay buffer using CPU storage.
    """
    return ReplayBuffer(
        storage=LazyTensorStorage(capacity),
        sampler=SamplerWithoutReplacement(drop_last=False),
        batch_size=batch_size
    )
