from contextlib import contextmanager
from contextvars import ContextVar

from . import _native, cuda
from ._native import (
    Tensor,
    blas_available,
    blas_info,
    broadcast_shapes,
    configure_cuda_allocator,
    configure_cuda_libraries,
    cuda_available,
    cuda_can_access_peer,
    cuda_libraries,
    cuda_memory_stats,
    cuda_synchronize,
    empty_cache,
    explain,
    get_float32_matmul_precision,
    memory_stats,
    reset_peak_memory_stats,
    set_float32_matmul_precision,
)
from .abstract import AbstractValue, eval_shape
from .autodiff import grad, jvp, linearize, value_and_grad, vjp
from .batching import batch, vmap
from .broadcasting import broadcast_arrays, broadcast_tensors, broadcast_to
from .composite import Composite, composite, mean_square, square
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
    "Composite",
    "CustomPrimitive",
    "CustomSchema",
    "Primitive",
    "Tensor",
    "autocast",
    "batch",
    "blas_available",
    "blas_info",
    "broadcast_arrays",
    "broadcast_shapes",
    "broadcast_tensors",
    "broadcast_to",
    "composite",
    "configure_cuda_allocator",
    "configure_cuda_libraries",
    "cuda",
    "cuda_available",
    "cuda_can_access_peer",
    "cuda_libraries",
    "cuda_memory_stats",
    "cuda_synchronize",
    "custom_op",
    "custom_primitives",
    "empty_cache",
    "eval_shape",
    "explain",
    "get_float32_matmul_precision",
    "grad",
    "jvp",
    "linearize",
    "mean_square",
    "memory_stats",
    "primitives",
    "register_kernel",
    "register_primitive",
    "register_rule",
    "reset_peak_memory_stats",
    "set_float32_matmul_precision",
    "square",
    "unregister",
    "value_and_grad",
    "vjp",
    "vmap",
]

for _name, _op in primitives.items():
    if _op.kind != "mutation":
        globals()[_name] = getattr(_native, _name)
        __all__.append(_name)

_autocast_device = ContextVar("arvon_autocast_device", default="cpu")
_autocast_dtype = ContextVar("arvon_autocast_dtype", default=None)


@contextmanager
def autocast(dtype="bfloat16", device="cpu"):
    """Cast float32 matmul inputs in this context, with float32 accumulation."""
    if device not in _native._backends:
        raise ValueError(f"expected one of {', '.join(_native._backends)}")
    if dtype not in ("float16", "bfloat16", "bf16", None):
        raise ValueError("expected float16, bfloat16 or None")
    device_token = _autocast_device.set(device)
    token = _autocast_dtype.set(dtype)
    try:
        yield
    finally:
        _autocast_dtype.reset(token)
        _autocast_device.reset(device_token)


def main() -> None:
    print("Hello from Arvon!")
