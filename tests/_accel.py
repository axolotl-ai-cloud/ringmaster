"""The accelerator the GPU tests run on (CUDA, XPU, ...), and its process-group backend."""

import torch
import torch.distributed as dist

from ringmaster.compat import default_device_type

DEVICE_TYPE = default_device_type()
DEVICE_COUNT = torch.accelerator.device_count() if torch.accelerator.is_available() else 0
MULTI_GPU = DEVICE_COUNT >= 2


def set_device(rank: int) -> None:
    torch.accelerator.set_device_index(rank)


def dist_backend() -> str:
    return dist.get_default_backend_for_device(DEVICE_TYPE)
