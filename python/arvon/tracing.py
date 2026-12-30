"""Level-ordered tracing protocol for Python transforms and custom primitives."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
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


def transform_frame(kind):
    return next((frame for frame in reversed(_stack.get()) if frame.kind == kind), None)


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


def _view(x, name, args, kwargs, hidden):
    """Apply a logical view below any enclosing transforms."""
    from . import _native

    if is_tracer(x):
        return _dispatch((x,), "_apply_view", name, (args, kwargs, hidden))
    if name == "scatter":
        # Transpose of basic indexing. Only the new destination is mutated.
        shape, key = args
        out = _native.Tensor(0, x.dtype, device=x.device)
        out = out.expand(x.shape[:hidden] + shape).copy()
        out[(slice(None),) * hidden + key] = x
        return out
    if name == "index" and not hidden:
        # Native scalar indexing returns a Python number. Keep the result
        # on the input device and preserve its dtype while tracing.
        (key,) = args
        keys = key if isinstance(key, tuple) else (key,)
        if sum(k is not Ellipsis for k in keys) == x.ndim and all(
            k is not None and not isinstance(k, slice) for k in keys
        ):
            return x[(None, *keys)].squeeze(0)
    return _native._view(x, name, args, kwargs, hidden)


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
        args = (a, b) if op.arity == 2 else (a,)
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

    def _view(self, name, *args, **kwargs):
        return _dispatch((self,), "_apply_view", name, (args, kwargs, 0))

    @property
    def T(self):
        return self._view("reverse")

    def __getitem__(self, key):
        return self._view("index", key)

    def reshape(self, *shape):
        return self._view("reshape", *shape)

    def view(self, *args, **kwargs):
        return self._view("view", *args, **kwargs)

    def flatten(self, start_dim=0, end_dim=-1):
        return self._view("flatten", start_dim, end_dim)

    def permute(self, *dims):
        return self._view("permute", *dims)

    def transpose(self, dim0, dim1):
        return self._view("transpose", dim0, dim1)

    def unsqueeze(self, dim):
        return self._view("unsqueeze", dim)

    def squeeze(self, dim=None):
        return self._view("squeeze", dim)

    def broadcast_to(self, shape):
        return self._view("broadcast_to", shape)

    def expand(self, *shape):
        return self._view("expand", *shape)
