"""Level-ordered tracing protocol for Python transforms and custom primitives."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from math import prod
from operator import index


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    kind: str
    level: int


_stack = ContextVar("arvon_trace_stack", default=())


@contextmanager
def trace(kind):
    stack = _stack.get()
    frame = Frame(kind, len(stack))
    token = _stack.set((*stack, frame))
    try:
        yield frame
    finally:
        _stack.reset(token)


def current_transform():
    stack = _stack.get()
    return stack[-1].kind if stack else None


def is_tracer(x):
    return isinstance(x, Tracer)


def at_level(value, frame):
    return is_tracer(value) and value.frame is frame


def _dispatch(args, method, primitive, params):
    # CPython may encounter the lower-level operand first (e.g. a captured
    # outer vector minus a mapped scalar). Only the highest level peels off.
    stack = _stack.get()
    top = None
    for x in args:
        if is_tracer(x):
            level = x.frame.level
            if level >= len(stack) or stack[level] is not x.frame:
                raise RuntimeError("a tracer escaped its transform scope")
            if top is None or level > top.frame.level:
                top = x
    if top is None:
        raise TypeError("dispatch requires a traced input")
    token = _stack.set(stack[: top.frame.level])
    try:
        return getattr(top, method)(primitive, args, params)
    finally:
        _stack.reset(token)


def dispatch_custom(primitive, args, params):
    return _dispatch(args, "_custom", primitive, params)


def validate_result(spec, value):
    from ._native import Tensor

    if not isinstance(value, Tensor) and not is_tracer(value):
        raise TypeError("a custom rule must return a Tensor")
    if value.shape != spec.shape or value.dtype != spec.dtype:
        raise ValueError("custom rule result disagrees with abstract evaluation")


def require_rule(primitive, kind):
    rule = primitive.get_rule(kind)
    if rule is None:
        raise NotImplementedError(f"{primitive.name} has no {kind} rule")
    return rule


def _axis(axis, rank):
    i = index(axis)
    if not -rank <= i < rank:
        raise ValueError("batch or operand axis out of range")
    return i % rank


def _dims(args):
    return (
        tuple(args[0])
        if len(args) == 1 and isinstance(args[0], (tuple, list))
        else args
    )


def _reshape_dims(original, shape):
    """Resolve a reshape when storage cannot supply the logical element count."""
    shape = tuple(map(index, shape))
    size = prod(original)
    if shape.count(-1) == 1:
        known = -prod(shape)
        if known <= 0:
            raise ValueError("cannot infer the logical dimension")
        shape = tuple(size // known if d == -1 else d for d in shape)
    if any(n < 0 for n in shape) or prod(shape) != size:
        raise ValueError("incompatible logical shape")
    return shape


class Tracer:
    """An operand visible at one transform level, with its parent value."""

    __slots__ = ("data", "frame")

    def __init__(self, data, frame):
        self.data = data
        self.frame = frame

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def __arvon_aval__(self):
        """Logical type at this level, excluding hidden batch axes."""
        return (self.shape, self.dtype, False)

    def __arvon_dispatch__(self, name, a, b, dim, keep):
        from .transforms import primitives

        op = primitives[name]
        if op.kind == "mutation":
            raise TypeError("mutation is not supported while tracing")
        args = (a, b) if op.kind in {"matmul", "binary"} else (a,)
        params = {"dim": dim, "keepdim": bool(keep)} if op.kind == "reduction" else {}
        return _dispatch(args, "_process", op, params)

    def expand_as(self, other):
        from ._native import Tensor

        if not isinstance(other, (Tensor, Tracer)):
            raise TypeError("expand_as expects a Tensor")
        return self.expand(other.shape)

    def __getattr__(self, name):
        from .transforms import primitives

        if name in primitives and primitives[name].kind != "mutation":
            return partial(primitives[name].bind, self)
        raise AttributeError(name)

    def __bool__(self):
        raise TypeError("a traced Tensor cannot control Python branching")

    def __neg__(self):
        return _primitive("neg")(self)

    def __abs__(self):
        return _primitive("abs")(self)

    def __add__(self, x):
        return _primitive("add")(self, x)

    def __sub__(self, x):
        return _primitive("sub")(self, x)

    def __mul__(self, x):
        return _primitive("mul")(self, x)

    def __truediv__(self, x):
        return _primitive("div")(self, x)

    def __floordiv__(self, x):
        return _primitive("floor_divide")(self, x)

    def __matmul__(self, x):
        return _primitive("matmul")(self, x)

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, x):
        return _primitive("sub")(x, self)

    def __rtruediv__(self, x):
        return _primitive("div")(x, self)

    def __rfloordiv__(self, x):
        return _primitive("floor_divide")(x, self)

    def __rmatmul__(self, x):
        return _primitive("matmul")(x, self)


def _primitive(name):
    from .transforms import primitives

    return primitives[name]
