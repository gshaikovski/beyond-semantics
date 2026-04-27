"""
GPU helpers: world size and per-device batch size.
"""
import torch


def get_world_size() -> int:
    """Number of processes for distributed training, or number of GPUs (>=1)."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    gpu_count = torch.cuda.device_count()
    return gpu_count if gpu_count > 0 else 1


def get_per_device_batch_size(global_batch_size: int) -> int:
    """Compute per-device batch size so that per_device * world_size == global."""
    world_size = get_world_size()
    if global_batch_size % world_size != 0:
        raise ValueError(
            f"Global batch size {global_batch_size} not divisible by {world_size} devices"
        )
    return global_batch_size // world_size
