"""Broadcast views backed by the same native shape rules as binary operators."""

from ._native import Tensor, broadcast_shapes
from .tracing import Tracer


def _as_tensor(x):
    return x if isinstance(x, (Tensor, Tracer)) else Tensor(x)


def broadcast_to(input, shape):
    """Return a read-only view of input broadcast to shape."""
    return _as_tensor(input).broadcast_to(shape)


def broadcast_tensors(*tensors):
    """Expand tensors to a common shape, preserving each device and dtype."""
    if not all(isinstance(x, (Tensor, Tracer)) for x in tensors):
        raise TypeError("broadcast_tensors expects Tensor arguments")
    shape = broadcast_shapes(*(x.shape for x in tensors))
    return tuple(x if x.shape == shape else x.expand(shape) for x in tensors)


def broadcast_arrays(*arrays):
    """Convert array-like inputs and return read-only views of a common shape."""
    tensors = tuple(map(_as_tensor, arrays))
    shape = broadcast_shapes(*(x.shape for x in tensors))
    return tuple(x.broadcast_to(shape) for x in tensors)
