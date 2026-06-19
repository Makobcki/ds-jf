import typing

import torch.distributed as dist

_CP_GROUP: dist.ProcessGroup | None = None
_DP_GROUP: dist.ProcessGroup | None = None


def init_topology_aware_groups(cp_size: int = 1) -> None:
    """Initializes context parallel and data parallel process groups with NVLink topology awareness.

    NVLink topology awareness is implemented by preferring processes on the same physical node
    to be in the same Context Parallel (CP) group to maximize NVLink utilization.
    """
    global _CP_GROUP, _DP_GROUP
    if not dist.is_initialized():
        return

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    if world_size % cp_size != 0:
        raise ValueError(f"World size {world_size} must be divisible by cp_size {cp_size}")

    dp_size = world_size // cp_size

    # Topology awareness: groups processes into chunks of size cp_size
    # Assuming local ranks [0, 1, 2, 3] on a node are connected via NVLink
    for i in range(dp_size):
        ranks = list(range(i * cp_size, (i + 1) * cp_size))
        group = typing.cast(dist.ProcessGroup | None, dist.new_group(ranks))
        if rank in ranks:
            _CP_GROUP = group

    for i in range(cp_size):
        ranks = list(range(i, world_size, cp_size))
        group = typing.cast(dist.ProcessGroup | None, dist.new_group(ranks))
        if rank in ranks:
            _DP_GROUP = group


def get_cp_group() -> dist.ProcessGroup | None:
    return _CP_GROUP


def get_dp_group() -> dist.ProcessGroup | None:
    return _DP_GROUP
