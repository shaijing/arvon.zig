"""Batching interpreter. Only the tracer sees a hidden leading dimension."""

from functools import wraps

from ._native import Tensor, _view
from .tracing import (
    Tracer,
    _axis,
    _dispatch,
    at_level,
    is_tracer,
    require_rule,
    trace,
    validate_result,
)


def _move(x, src, dst):
    if src == dst:
        return x
    order = list(range(x.ndim))
    order.insert(dst, order.pop(src))
    return x.permute(order)


def _align(x, rank, frame):
    # Pad inside the hidden batch axis for normal right-aligned broadcasting.
    if not at_level(x, frame):
        return x
    data = x.data
    for _ in range(rank - x.ndim):
        data = data.unsqueeze(1)
    return data


def _contract(op, a, b, frame):
    # Lift vectors to one-row / one-column matrices so the mapped dimension
    # never participates in a contraction, including vector-vector dot.
    if not a.ndim or not b.ndim:
        raise ValueError("matmul requires at least one logical dimension")
    left, right = a.ndim == 1, b.ndim == 1
    rank = max(a.ndim, b.ndim, 2)
    a = _align(a, rank, frame)
    b = _align(b, rank - int(right), frame)
    if left and a.ndim == 1:
        a = a.unsqueeze(-2)
    if right:
        b = b.unsqueeze(-1)
    result = op(a, b)
    if left:
        result = result.squeeze(-2)
    if right:
        result = result.squeeze(-1)
    return result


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
        a = args[0]
        if op.kind == "unary":
            result = op(a.data)
        elif op.kind == "binary":
            rank = max(getattr(x, "ndim", 0) for x in args)
            result = op(*(_align(x, rank, self.frame) for x in args))
        elif op.kind == "matmul":
            result = _contract(op, *args, self.frame)
        elif op.kind == "reduction":
            dim = params["dim"]
            keep = params["keepdim"]
            axes = (
                dim
                if isinstance(dim, (tuple, list))
                else (() if dim is None else (dim,))
            )
            if not a.ndim:
                for axis in axes:
                    _axis(axis, 1)
                if len(axes) > 1:
                    raise ValueError("duplicate reduction dimension")
                result = op(a.data.unsqueeze(1), dim=1)
            else:
                axes = tuple(_axis(i, a.ndim) + 1 for i in axes or range(a.ndim))
                result = op(a.data, dim=axes, keepdim=bool(keep))
        else:
            raise TypeError("mutation cannot be batched")
        return self._wrap(result)

    def _apply_view(self, name, _, params):
        args, kwargs, hidden = params
        if is_tracer(self.data):
            result = _dispatch(
                (self.data,), "_apply_view", name, (args, kwargs, hidden + 1)
            )
        else:
            result = _view(self.data, name, args, kwargs, hidden + 1)
        return self._wrap(result)

    def astype(self, dtype):
        return self._wrap(self.data.astype(dtype))

    def copy(self):
        return self._wrap(self.data.copy())


def batch(fun, in_axes=0, out_axes=0):
    """Map a pure Tensor function over an axis using the native batched kernels."""

    @wraps(fun)
    def mapped(*args):
        with trace("batch") as frame:
            return apply(frame, args)

    def apply(frame, args):
        axes = in_axes if isinstance(in_axes, (tuple, list)) else (in_axes,) * len(args)
        size = None
        inputs = []
        for x, axis in zip(args, axes, strict=True):
            if axis is None:
                inputs.append(x)
                continue
            if not isinstance(x, Tensor) and not is_tracer(x):
                raise TypeError("mapped inputs must be Tensors")
            data = _move(x, _axis(axis, x.ndim), 0)
            if size is not None and data.shape[0] != size:
                raise ValueError("mapped axes must have equal sizes")
            size = data.shape[0]
            inputs.append(_Batch(data, frame))
        if size is None:
            raise ValueError("batch needs a mapped axis")

        def unwrap(y, axis):
            if at_level(y, frame):
                if axis is None:
                    raise ValueError("a mapped output needs an output axis")
                data = y.data
            elif axis is None:
                return y
            else:
                if not isinstance(y, Tensor) and not is_tracer(y):
                    y = Tensor(y)
                data = y.unsqueeze(0).expand(size, *y.shape)
            return _move(data, 0, _axis(axis, data.ndim))

        result = fun(*inputs)
        if isinstance(result, (tuple, list)):
            axes = (
                out_axes
                if isinstance(out_axes, (tuple, list))
                else (out_axes,) * len(result)
            )
            return type(result)(unwrap(y, i) for y, i in zip(result, axes, strict=True))
        return unwrap(result, out_axes)

    return mapped


vmap = batch
