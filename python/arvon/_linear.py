"""Record and transpose the linear operations in a JVP, using logical shapes."""

from dataclasses import dataclass
from math import prod
from operator import index

from . import _native
from .abstract import AbstractValue
from .tracing import Tracer, _view, at_level


def _unbroadcast(g, shape, hidden=0):
    extra = g.ndim - len(shape)
    axes = tuple(
        i
        for i in range(hidden, g.ndim)
        if i < hidden + extra or (shape[i - extra] == 1 and g.shape[i] != 1)
    )
    if axes:
        g = g.sum(dim=axes, keepdim=True)
    return g.reshape(shape) if extra else g


def _reduce_transpose(g, shape, params, mean):
    dim = params["dim"]
    dims = dim if isinstance(dim, (tuple, list, range)) else (dim,)
    axes = range(len(shape))
    if shape and dim is not None and dims:
        axes = tuple(index(d) % len(shape) for d in dims)
    if not params["keepdim"]:
        for i in sorted(axes):
            g = g.unsqueeze(i)
    g = g.expand(shape)
    return g / prod(shape[i] for i in axes) if mean else g


def _matmul_transpose(g, a, b, left):
    # Restore the implicit row and column before taking matrix transposes.
    if len(b.shape) == 1:
        g = g.unsqueeze(-1)
    if len(a.shape) == 1:
        g = g.unsqueeze(-2)
    if left:
        b = b.unsqueeze(-1) if b.ndim == 1 else b
        dx = g @ b.transpose(-1, -2)
        return dx.squeeze(-2) if len(a.shape) == 1 else dx
    a = a.unsqueeze(-2) if a.ndim == 1 else a
    dx = a.transpose(-1, -2) @ g
    return dx.squeeze(-1) if len(b.shape) == 1 else dx


def _view_transpose(g, shape, name, params):
    args, _, hidden = params
    if name == "index":
        (key,) = args
        keys = key if isinstance(key, tuple) else (key,)
        return _view(g, "scatter", (shape[hidden:], keys), {}, hidden)
    if name == "scatter":
        return _view(g, "index", (args[1],), {}, hidden)
    if name in ("expand", "broadcast_to"):
        return _unbroadcast(g, shape, hidden)
    if name in ("reverse", "transpose"):
        return _view(g, name, *params)
    if name == "permute":
        axes = (
            args[0]
            if len(args) == 1 and isinstance(args[0], (tuple, list, range))
            else args
        )
        inverse = [0] * len(axes)
        for i, axis in enumerate(axes):
            inverse[index(axis)] = i
        return _view(g, name, (inverse,), {}, hidden)
    return g.reshape(shape)


@dataclass(frozen=True, slots=True)
class _Var:
    slot: int
    shape: tuple
    dtype: str


@dataclass(slots=True)
class _Equation:
    op: object
    args: tuple
    params: object

    def evaluate(self, values):
        args = tuple(values[x.slot] if isinstance(x, _Var) else x for x in self.args)
        if self.op == "astype":
            return args[0].astype(self.params)
        if isinstance(self.op, str):
            return _view(args[0], self.op, *self.params)
        if self.op.name == "matmul":
            from . import autocast

            with autocast(None):
                return self.op(*args)
        return self.op(*args, **self.params)

    def transpose(self, g, i):
        x = self.args[i]
        if self.op == "astype":
            return g.astype(x.dtype)
        if isinstance(self.op, str):
            return _view_transpose(g, x.shape, self.op, self.params)
        name = self.op.name
        if name in ("sum", "mean"):
            return _reduce_transpose(g, x.shape, self.params, name == "mean")
        if name == "neg" or (name == "sub" and i == 1):
            g = -g
        elif name == "mul":
            g = g * self.args[1 - i]
        elif name == "div":
            g = g / self.args[1]
        elif name == "matmul":
            from . import autocast

            with autocast(None):
                g = _matmul_transpose(g, *self.args, i == 0)
        return _unbroadcast(g, x.shape)


class Linear(Tracer):
    """A symbolic tangent. Equations hold slot references, never the trace."""

    __slots__ = ("equations", "var")

    def __init__(self, spec, frame, equations):
        super().__init__(spec, frame)
        self.equations = equations
        self.var = _Var(len(equations), spec.shape, spec.dtype)

    def _record(self, spec, op, args, params):
        out = Linear(spec, self.frame, self.equations)
        inputs = tuple(x.var if at_level(x, self.frame) else x for x in args)
        self.equations.append(_Equation(op, inputs, params))
        return out

    def _process(self, op, args, params):
        active = tuple(at_level(x, self.frame) for x in args)
        if op.name in ("mul", "matmul"):
            linear = not all(active)
        elif op.name == "div":
            linear = not active[1]
        else:
            linear = op.name in ("add", "sub", "neg", "sum", "mean")
        if not linear:
            raise TypeError(f"{op.name} is not linear in its tangent arguments")
        if isinstance(params.get("dim"), list):
            params["dim"] = tuple(params["dim"])
        return self._record(op.abstract_eval(*args, **params), op, args, params)

    def _custom(self, op, args, params):
        raise NotImplementedError(f"{op.name} has no linear transpose rule")

    def _apply_view(self, name, _, params):
        args, kwargs, hidden = params
        args = tuple(tuple(a) if isinstance(a, list) else a for a in args)
        params = args, kwargs, hidden
        if name == "scatter":
            shape = self.shape[:hidden] + args[0]
            spec = AbstractValue(shape, self.dtype)
        else:
            layout = self.shape, self.dtype, None
            shape, dtype, _ = _native._view(layout, name, *params)
            spec = AbstractValue(shape, dtype)
        return self._record(spec, name, (self,), params)

    def astype(self, dtype):
        spec = AbstractValue(self.shape, dtype)
        return self._record(spec, "astype", (self,), spec.dtype)

    def copy(self):
        return self


def transpose(equations, outputs, seeds):
    """Accumulate all uses of each variable, skipping unreachable equations."""
    grads = {}

    def add(var, g):
        if g.dtype != var.dtype:
            g = g.astype(var.dtype)
        prev = grads.get(var.slot)
        grads[var.slot] = g if prev is None else prev + g

    for out, seed in zip(outputs, seeds, strict=True):
        if isinstance(out, _Var):
            add(out, seed)
    for slot in reversed(range(len(equations))):
        eqn = equations[slot]
        if eqn is None or slot not in grads:
            continue
        g = grads.pop(slot)
        for i, x in enumerate(eqn.args):
            if isinstance(x, _Var):
                add(x, eqn.transpose(g, i))
    return grads
