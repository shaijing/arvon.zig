from contextlib import contextmanager
from contextvars import ContextVar

from ._native import (
    Tensor,
    abs,
    add,
    broadcast_shapes,
    configure_cuda_libraries,
    cuda_available,
    cuda_libraries,
    div,
    empty_cache,
    exp,
    explain,
    floor_divide,
    log,
    matmul,
    max,
    mean,
    memory_stats,
    min,
    mul,
    neg,
    reset_peak_memory_stats,
    sqrt,
    sub,
    sum,
    sum_squares,
)
from .abstract import AbstractValue
from .batching import batch, vmap
from .broadcasting import broadcast_arrays, broadcast_tensors, broadcast_to
from .custom import (
    CustomPrimitive,
    CustomSchema,
    custom_primitives,
    register_kernel,
    register_primitive,
    register_rule,
    unregister,
)
from .tracing import traceable
from .transforms import Primitive, jet, jvp, linear_transpose, primitives, trans, vjp

__all__ = [
    "AbstractValue",
    "CustomPrimitive",
    "CustomSchema",
    "Primitive",
    "Tensor",
    "abs",
    "add",
    "autocast",
    "batch",
    "broadcast_arrays",
    "broadcast_shapes",
    "broadcast_tensors",
    "broadcast_to",
    "configure_cuda_libraries",
    "cuda_available",
    "cuda_libraries",
    "custom_primitives",
    "div",
    "empty_cache",
    "exp",
    "explain",
    "floor_divide",
    "jet",
    "jvp",
    "linear_transpose",
    "log",
    "matmul",
    "max",
    "mean",
    "memory_stats",
    "min",
    "mul",
    "neg",
    "primitives",
    "register_kernel",
    "register_primitive",
    "register_rule",
    "reset_peak_memory_stats",
    "sqrt",
    "sub",
    "sum",
    "sum_squares",
    "traceable",
    "trans",
    "unregister",
    "vjp",
    "vmap",
]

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
