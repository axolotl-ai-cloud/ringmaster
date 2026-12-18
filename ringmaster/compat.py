"""Torch version gating for context parallelism.

The feature is hard-gated on torch >= 2.11 (see ``require_torch``); a version bump
only has to be reconciled here.
"""

from __future__ import annotations

from functools import lru_cache

MIN_TORCH = (2, 11)


@lru_cache(maxsize=1)
def torch_version() -> tuple[int, int]:
    import torch

    parts = torch.__version__.split("+")[0].split(".")
    return int(parts[0]), int(parts[1])


@lru_cache(maxsize=1)
def has_min_torch() -> bool:
    return torch_version() >= MIN_TORCH


def require_torch() -> None:
    if not has_min_torch():
        import torch

        major, minor = MIN_TORCH
        raise RuntimeError(
            f"ringmaster requires torch>={major}.{minor} for context parallelism; "
            f"found {torch.__version__}. Upgrade torch or disable context_parallel."
        )


def default_device_type() -> str:
    """The active accelerator's device type (``cuda``, ``xpu``, ...), or ``cpu``."""
    import torch

    accelerator = torch.accelerator.current_accelerator()
    return accelerator.type if accelerator is not None else "cpu"


def on_accelerator(tensor) -> bool:
    """True for tensors on a GPU-class device, which is where the flash kernels run."""
    return tensor.device.type not in ("cpu", "meta")


def mesh_device_type() -> str:
    """Device type for a mesh ringmaster builds: ``cpu`` under a gloo-only process group, which
    can only move host tensors, else the active accelerator."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_backend() == "gloo":
        return "cpu"
    return default_device_type()
