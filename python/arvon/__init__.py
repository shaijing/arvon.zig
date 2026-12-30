from contextlib import contextmanager
from contextvars import ContextVar

from . import _native
from ._native import (
    Tensor,
    broadcast_shapes,
    configure_cuda_libraries,
    cuda_available,
    cuda_libraries,
    empty_cache,
    explain,
    memory_stats,
    reset_peak_memory_stats,
)
from .abstract import AbstractValue, eval_shape
from .batching import batch, vmap
from .broadcasting import broadcast_arrays, broadcast_tensors, broadcast_to
from .custom import (
    CustomPrimitive,
    CustomSchema,
    custom_op,
    custom_primitives,
    register_kernel,
    register_primitive,
    register_rule,
    unregister,
)
from .transforms import Primitive, primitives

__all__ = [
    "AbstractValue",
    "CustomPrimitive",
    "CustomSchema",
    "Primitive",
    "Tensor",
    "autocast",
    "batch",
    "broadcast_arrays",
    "broadcast_shapes",
    "broadcast_tensors",
    "broadcast_to",
    "configure_cuda_libraries",
    "cuda_available",
    "cuda_libraries",
    "custom_op",
    "custom_primitives",
    "empty_cache",
    "eval_shape",
    "explain",
    "memory_stats",
    "primitives",
    "register_kernel",
    "register_primitive",
    "register_rule",
    "reset_peak_memory_stats",
    "unregister",
    "vmap",
]

for _name, _op in primitives.items():
    if _op.kind != "mutation":
        globals()[_name] = getattr(_native, _name)
        __all__.append(_name)

_autocast_dtype = ContextVar("arvon_autocast_dtype", default=None)


@contextmanager
def autocast(dtype="bfloat16"):
    """Cast float32 matmul inputs in this context, with float32 accumulation."""
    if dtype not in ("float16", "bfloat16", "bf16", None):
        raise ValueError("expected float16, bfloat16 or None")
    token = _autocast_dtype.set(dtype)
    try:
        yield
    finally:
        _autocast_dtype.reset(token)


def main() -> None:
    print("Hello from Arvon!")
