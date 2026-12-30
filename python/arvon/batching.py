"""Batching interpreter. Only the tracer sees a hidden leading dimension."""

from functools import wraps
from operator import index

from . import _native
from ._native import Tensor
from .tracing import (
    Tracer,
    _axis,
    _view,
    at_level,
    require_rule,
    trace,
    transform_frame,
    validate_result,
)
from .tree import tree_flatten, tree_unflatten


def _move(x, src, dst):
    if src == dst:
        return x
    order = list(range(x.ndim))
    order.insert(dst, order.pop(src))
    return x.permute(order)


def _align(x, rank, frame, column=False):
    if not at_level(x, frame):
        return x
    if rank == x.ndim:
        return x.data
    return _view(x.data, "pad", (rank, column), {}, 1)


def _elementwise(op, args, frame, params):
    rank = max(getattr(x, "ndim", 0) for x in args)
    return op(*(_align(x, rank, frame) for x in args))


def _contract(op, args, frame, params):
    a, b = args
    rank, left, right = _native._batch_matmul(a.shape, b.shape)
    # Shared vectors need only their missing row/column, mapped operands
    # additionally need padding between the mapping and matrix axes.
    x = a.unsqueeze(-2) if left and not at_level(a, frame) else _align(a, rank, frame)
    y = (
        b.unsqueeze(-1)
        if right and not at_level(b, frame)
        else _align(b, rank, frame, right)
    )
    result = op(x, y)
    if left:
        result = result.squeeze(-2)
    if right:
        result = result.squeeze(-1)
    return result


def _reduce(op, args, frame, params):
    (x,) = args
    axes = _native._batch_reduction(x.ndim, params["dim"])
    if not x.ndim:
        return op(x.data.unsqueeze(1), dim=axes)
    return op(x.data, dim=axes, keepdim=params["keepdim"])


_RULES = {
    "elementwise": _elementwise,
    "contraction": _contract,
    "reduction": _reduce,
}


class _Batch(Tracer):
    __slots__ = ()

    def _wrap(self, result):
        return _Batch(result, self.frame)

    @property
    def shape(self):
        return self.data.shape[1:]

    def _custom(self, primitive, args, params):
        rule = require_rule(primitive, "batch")
        expected = primitive.abstract_eval(*args, **params)
        axes = tuple(0 if at_level(x, self.frame) else None for x in args)
        values = tuple(
            x.data if axis == 0 else x for x, axis in zip(args, axes, strict=True)
        )
        result, axis = rule(values, axes, **params)
        if axis is None:
            validate_result(expected, result)
            return result
        result = _move(result, _axis(axis, result.ndim), 0)
        if result.shape[0] != self.data.shape[0]:
            raise ValueError("batch rule returned an incompatible mapped dimension")
        mapped = self._wrap(result)
        validate_result(expected, mapped)
        return mapped

    def _process(self, op, args, params):
        rule = _RULES.get(op.batch_rule)
        if rule is None:
            raise TypeError(f"{op.name} cannot be batched")
        return self._wrap(rule(op, args, self.frame, params))

    def _apply_view(self, name, _, params):
        args, kwargs, hidden = params
        return self._wrap(_view(self.data, name, args, kwargs, hidden + 1))

    def astype(self, dtype):
        return self._wrap(self.data.astype(dtype))

    def copy(self):
        return self._wrap(self.data.copy())


def _inputs(args, in_axes):
    leaves, spec = tree_flatten(args)
    if len(args) == 1 and isinstance(in_axes, dict):
        in_axes = (in_axes,)
    mapped = []
    size = None
    for i, (x, axis) in enumerate(zip(leaves, spec.axes(in_axes), strict=True)):
        if axis is None:
            continue
        if not isinstance(x, (Tensor, Tracer)):
            raise TypeError("mapped inputs must be Tensors")
        data = _move(x, _axis(axis, x.ndim), 0)
        if size is not None and data.shape[0] != size:
            raise ValueError("mapped axes must have equal sizes")
        size = data.shape[0]
        leaves[i] = data
        mapped.append(i)
    if size is None:
        raise ValueError("batch needs a mapped axis")
    return leaves, spec, mapped, size


def _unwrap(y, axis, frame, size):
    if at_level(y, frame):
        if axis is None:
            raise ValueError("a mapped output needs an output axis")
        return y.data
    if axis is None:
        return y
    if not isinstance(y, (Tensor, Tracer)):
        shape_frame = transform_frame("eval_shape")
        if shape_frame is not None:
            from .abstract import AbstractValue, _Shape

            y = _Shape(AbstractValue.from_value(y), shape_frame)
        else:
            y = Tensor(y)
    return y.expand(size, *y.shape)


def _physical(y):
    # Chunk writes bypass transforms only for private, newly allocated
    # destinations. Any outer mappings remain on the returned value.
    frames = []
    while isinstance(y, _Batch):
        frames.append(y.frame)
        y = y.data
    return y, frames


def _append(dst, y, start, stop, size):
    src, frames = _physical(y)
    axis = len(frames)
    if src.shape[axis] != stop - start:
        raise ValueError("unexpected batch chunk length")
    if isinstance(src, Tracer):
        # An enclosing derivative must see how disjoint chunks are joined.
        # The transpose of each scatter extracts just that chunk's seed.
        shape = (size, *y.shape[1:])
        part = _view(y, "scatter", (shape, (slice(start, stop),)), {}, 0)
        return part if dst is None else dst + part
    if dst is None:
        out = _native._batch_empty(src, axis, size)
        dst = out
        for frame in reversed(frames):
            dst = _Batch(dst, frame)
    else:
        out, previous = _physical(dst)
        if (
            frames != previous
            or src.dtype != out.dtype
            or src.device != out.device
            or src.shape[:axis] != out.shape[:axis]
            or src.shape[axis + 1 :] != out.shape[axis + 1 :]
        ):
            raise ValueError("inconsistent batch chunk outputs")
    out[(slice(None),) * axis + (slice(start, stop),)] = src
    return dst


def batch(fun, in_axes=0, out_axes=0, *, chunk_size=None):
    """Map a pure Tensor function over positional inputs.

    Axis specifications can mirror nested tuple, list and dict inputs or
    outputs. None marks shared leaves. Keyword arguments are passed through
    unchanged. A positive chunk_size bounds intermediate batch lengths.
    """
    if chunk_size is not None:
        chunk_size = index(chunk_size)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

    @wraps(fun)
    def mapped(*args, **kwargs):
        inputs, spec, indices, size = _inputs(args, in_axes)
        # Shape evaluation needs only one pass, including for empty inputs.
        chunked = (
            chunk_size is not None
            and size > chunk_size
            and transform_frame("eval_shape") is None
        )
        step = chunk_size if chunked else max(1, size)
        output_spec = None
        for start in range(0, max(1, size), step):
            stop = min(size, start + step)
            with trace("batch") as frame:
                values = inputs.copy()
                for i in indices:
                    data = inputs[i][start:stop] if chunked else inputs[i]
                    values[i] = _Batch(data, frame)
                result, current = tree_flatten(
                    fun(*tree_unflatten(spec, values), **kwargs)
                )
                if output_spec is None:
                    output_spec = current
                    axes = list(current.axes(out_axes))
                    outputs = [None] * len(result)
                elif current != output_spec:
                    raise ValueError("inconsistent batch chunk output trees")
                for i, axis in enumerate(axes):
                    y = _unwrap(result[i], axis, frame, stop - start)
                    if chunked and axis is not None:
                        outputs[i] = _append(outputs[i], y, start, stop, size)
                    elif not start:
                        outputs[i] = y
                    del y
                del result
        for i, axis in enumerate(axes):
            if axis is not None:
                y = outputs[i]
                outputs[i] = _move(y, 0, _axis(axis, y.ndim))
        return tree_unflatten(output_spec, outputs)

    return mapped


vmap = batch
