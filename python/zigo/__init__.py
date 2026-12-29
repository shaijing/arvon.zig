from contextlib import contextmanager
from contextvars import ContextVar

from ._native import (
    Tensor,
    abs,
    add,
    cuda_available,
    div,
    empty_cache,
    exp,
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
from .batching import batch, vmap
from .transforms import Primitive, jet, jvp, linear_transpose, primitives, trans, vjp

__all__ = [
    "Primitive",
    "Tensor",
    "abs",
    "add",
    "autocast",
    "batch",
    "cuda_available",
    "div",
    "empty_cache",
    "exp",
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
    "reset_peak_memory_stats",
    "sqrt",
    "sub",
    "sum",
    "sum_squares",
    "trans",
    "vjp",
    "vmap",
]

_autocast_dtype = ContextVar("zigo_autocast_dtype", default=None)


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
    print("Hello from zigo!")
