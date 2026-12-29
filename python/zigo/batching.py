"""Batching interpreter. Only the tracer sees a hidden leading dimension."""

from functools import partial, wraps
from math import prod
from operator import index

from ._native import Tensor
from .transforms import primitives


def _axis(axis, rank):
    i = index(axis)
    if not -rank <= i < rank:
        raise ValueError("batch or operand axis out of range")
    return i % rank


def _move(x, src, dst):
    if src == dst:
        return x
    order = list(range(x.ndim))
    order.insert(dst, order.pop(src))
    return x.permute(order)


def _dims(args):
    return (
        tuple(args[0])
        if len(args) == 1 and isinstance(args[0], (tuple, list))
        else args
    )


def _align(x, rank):
    # Pad inside the hidden batch axis for normal right-aligned broadcasting.
    if not isinstance(x, _Batch):
        return x
    data = x.data
    for _ in range(rank - x.ndim):
        data = data.unsqueeze(1)
    return data


def _contract(op, a, b):
    # Lift vectors to one-row / one-column matrices so the mapped dimension
    # never participates in a contraction, including vector-vector dot.
    if not a.ndim or not b.ndim:
        raise ValueError("matmul requires at least one logical dimension")
    left, right = a.ndim == 1, b.ndim == 1
    if left:
        a = a.unsqueeze(-2)
    if right:
        b = b.unsqueeze(-1)
    rank = max(a.ndim, b.ndim)
    result = op(_align(a, rank), _align(b, rank))
    if left:
        result = result.squeeze(-2)
    if right:
        result = result.squeeze(-1)
    return result


class _Batch:
    __slots__ = ("data",)

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        return self.data.shape[1:]

    @property
    def ndim(self):
        return self.data.ndim - 1

    @property
    def dtype(self):
        return self.data.dtype

    def __zigo_batch__(self, name, a, b, dim, keep):
        op = primitives[name]
        if op.kind == "unary":
            result = op(a.data)
        elif op.kind == "binary":
            rank = max(getattr(a, "ndim", 0), getattr(b, "ndim", 0))
            result = op(_align(a, rank), _align(b, rank))
        elif op.kind == "matmul":
            result = _contract(op, a, b)
        elif op.kind == "reduction":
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
        return _Batch(result)

    def __getattr__(self, name):
        if name in primitives and primitives[name].kind != "mutation":
            return partial(primitives[name].bind, self)
        raise AttributeError(name)

    def __bool__(self):
        raise TypeError("a mapped Tensor cannot control Python branching")

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        return _Batch(self.data[(slice(None), *key)])

    def reshape(self, *shape):
        shape = _dims(shape)
        if self.data.shape[0] == 0:
            # An empty batch hides the logical element count from reshape.
            if shape.count(-1) == 1:
                known = -prod(shape)
                if known <= 0:
                    raise ValueError("cannot infer the logical dimension")
                shape = tuple(
                    prod(self.shape) // known if d == -1 else d for d in shape
                )
            if prod(shape) != prod(self.shape):
                raise ValueError("incompatible logical shape")
        return _Batch(self.data.reshape(self.data.shape[0], *shape))

    def expand(self, *shape):
        shape = _dims(shape)
        return _Batch(_align(self, len(shape)).expand(self.data.shape[0], *shape))

    def transpose(self, dim0, dim1):
        return _Batch(
            self.data.transpose(_axis(dim0, self.ndim) + 1, _axis(dim1, self.ndim) + 1)
        )

    def permute(self, *dims):
        return _Batch(
            self.data.permute(0, *(_axis(i, self.ndim) + 1 for i in _dims(dims)))
        )

    @property
    def T(self):
        return self.permute(*reversed(range(self.ndim)))

    def unsqueeze(self, dim):
        return _Batch(self.data.unsqueeze(1 + _axis(dim, self.ndim + 1)))

    def squeeze(self, dim=None):
        if dim is not None:
            return _Batch(self.data.squeeze(1 + _axis(dim, self.ndim)))
        return self.reshape(tuple(n for n in self.shape if n != 1))

    def astype(self, dtype):
        return _Batch(self.data.astype(dtype))

    def copy(self):
        return _Batch(self.data.copy())

    def __neg__(self):
        return primitives["neg"](self)

    def __abs__(self):
        return primitives["abs"](self)

    def __add__(self, x):
        return primitives["add"](self, x)

    def __sub__(self, x):
        return primitives["sub"](self, x)

    def __mul__(self, x):
        return primitives["mul"](self, x)

    def __truediv__(self, x):
        return primitives["div"](self, x)

    def __floordiv__(self, x):
        return primitives["floor_divide"](self, x)

    def __matmul__(self, x):
        return primitives["matmul"](self, x)

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, x):
        return primitives["sub"](x, self)

    def __rtruediv__(self, x):
        return primitives["div"](x, self)

    def __rfloordiv__(self, x):
        return primitives["floor_divide"](x, self)

    def __rmatmul__(self, x):
        return primitives["matmul"](x, self)


def batch(fun, in_axes=0, out_axes=0):
    """Map a pure Tensor function over an axis using the native batched kernels."""

    @wraps(fun)
    def mapped(*args):
        axes = in_axes if isinstance(in_axes, (tuple, list)) else (in_axes,) * len(args)
        size = None
        inputs = []
        for x, axis in zip(args, axes, strict=True):
            if axis is None:
                inputs.append(x)
                continue
            if not isinstance(x, Tensor):
                raise TypeError("mapped inputs must be Tensors")
            data = _move(x, _axis(axis, x.ndim), 0)
            if size is not None and data.shape[0] != size:
                raise ValueError("mapped axes must have equal sizes")
            size = data.shape[0]
            inputs.append(_Batch(data))
        if size is None:
            raise ValueError("batch needs a mapped axis")

        def unwrap(y, axis):
            if isinstance(y, _Batch):
                if axis is None:
                    raise ValueError("a mapped output needs an output axis")
                data = y.data
            elif axis is None:
                return y
            else:
                if not isinstance(y, Tensor):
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
