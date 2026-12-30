"""Functional differentiation by JVP tracing and transposition of linear terms."""

from dataclasses import dataclass
from functools import wraps
from operator import index

from ._linear import Linear, _Var, transpose
from ._native import Tensor
from .abstract import AbstractValue, _Shape
from .tracing import (
    Tracer,
    _view,
    at_level,
    require_rule,
    trace,
    transform_frame,
    validate_result,
)
from .tree import tree_flatten, tree_unflatten


def _check_float(x):
    if not isinstance(x, (Tensor, Tracer)) or x.dtype not in (
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ):
        raise TypeError("differentiation requires real floating-point Tensors")


def _device(x):
    while isinstance(x, Tracer):
        x = x.data
    return getattr(x, "device", None)


@dataclass(frozen=True, slots=True)
class _Signature:
    """Keep seed validation independent of the lifetime of primal storage."""

    shape: tuple
    dtype: str
    device: str | None

    @classmethod
    def of(cls, x):
        return cls(x.shape, x.dtype, _device(x))


def _full(x, value):
    frame = transform_frame("eval_shape")
    if frame is not None:
        return _Shape(AbstractValue(x.shape, x.dtype), frame)
    return Tensor(value, x.dtype, device=_device(x)).expand(x.shape)


def _seeds(tree, spec, primals):
    seeds, structure = tree_flatten(tree)
    if structure != spec:
        raise ValueError("derivative tree must match the primal tree")
    for seed, x in zip(seeds, primals, strict=True):
        _check_float(seed)
        devices = _device(seed), _device(x)
        mismatch = None not in devices and devices[0] != devices[1]
        if seed.shape != x.shape or seed.dtype != x.dtype or mismatch:
            raise ValueError("derivative must match primal shape, dtype and device")
    return seeds


def _tangent(op, xs, ts, y, params):
    # None denotes an inactive input. Skip its term entirely: computing
    # zero times an infinite coefficient could otherwise introduce NaNs.
    x, dx = xs[0], ts[0]
    match op.name:
        case "neg" | "mean" | "sum":
            return op(dx, **params)
        case "sum_squares":
            return (2 * x * dx).sum(**params)
        case "exp":
            return y * dx
        case "log":
            return dx / x
        case "sqrt":
            return dx / (2 * y)
        case "add" | "sub":
            if dx is None:
                return ts[1] if op.name == "add" else -ts[1]
            return dx if ts[1] is None else op(*ts)
        case "mul" | "matmul":
            # Make the precision of autocast products explicit in the linear
            # program. A saved map can run after the context has exited.
            if (
                op.name == "matmul"
                and x.dtype == xs[1].dtype == "float32"
                and y.dtype != "float32"
            ):
                x, rhs = (a.astype(y.dtype) for a in xs)
                xs = x, rhs
                ts = tuple(t.astype(y.dtype) if t is not None else None for t in ts)
                dx = ts[0]
            if dx is None:
                return op(x, ts[1])
            term = op(dx, xs[1])
            return term if ts[1] is None else term + op(x, ts[1])
        case "div":
            if ts[1] is not None:
                term = y * ts[1]
                dx = -term if dx is None else dx - term
            return dx / xs[1]
        case _:
            raise NotImplementedError(f"{op.name} has no jvp rule")


class _JVP(Tracer):
    __slots__ = ("tangent",)

    def __init__(self, data, frame, tangent):
        super().__init__(data, frame)
        self.tangent = tangent

    def _split(self, args):
        xs = tuple(x.data if at_level(x, self.frame) else x for x in args)
        ts = tuple(x.tangent if at_level(x, self.frame) else None for x in args)
        return xs, ts

    def _process(self, op, args, params):
        xs, ts = self._split(args)
        y = op(*xs, **params)
        _check_float(y)
        dy = _tangent(op, xs, ts, y, params)
        # An inactive operand may still change the output shape or precision.
        if dy.shape != y.shape:
            dy = dy.expand(y.shape)
        if dy.dtype != y.dtype:
            dy = dy.astype(y.dtype)
        return _JVP(y, self.frame, dy)

    def _custom(self, op, args, params):
        rule = require_rule(op, "jvp")
        expected = op.abstract_eval(*args, **params)
        xs, ts = self._split(args)
        ts = tuple(_full(x, 0) if t is None else t for x, t in zip(xs, ts, strict=True))
        y, dy = rule(xs, ts, **params)
        validate_result(expected, y)
        validate_result(expected, dy)
        _check_float(y)
        return _JVP(y, self.frame, dy)

    def _apply_view(self, name, _, params):
        y = _view(self.data, name, *params)
        if y.dtype != self.dtype:
            raise TypeError("dtype reinterpretation is not differentiable")
        # A tangent can have different strides from the primal.
        if name == "view":
            dy = self.tangent.reshape(y.shape)
        else:
            dy = _view(self.tangent, name, *params)
        return _JVP(y, self.frame, dy)

    def astype(self, dtype):
        y = self.data.astype(dtype)
        _check_float(y)
        return _JVP(y, self.frame, self.tangent.astype(dtype))

    def copy(self):
        return _JVP(self.data.copy(), self.frame, self.tangent.copy())


def _forward(fun, inputs, spec, tangents):
    with trace("jvp") as frame:
        args = tree_unflatten(
            spec, (_JVP(x, frame, t) for x, t in zip(inputs, tangents, strict=True))
        )
        outputs, result_spec = tree_flatten(fun(*args))
        ys, dys = [], []
        for out in outputs:
            _check_float(out)
            if at_level(out, frame):
                ys.append(out.data)
                dys.append(out.tangent)
            else:
                ys.append(out)
                dys.append(_full(out, 0))
    return ys, dys, result_spec


def _inputs(primals):
    if not isinstance(primals, (tuple, list)):
        raise TypeError("primals must be a tuple or list of positional arguments")
    inputs, spec = tree_flatten(primals)
    for x in inputs:
        _check_float(x)
    return inputs, spec


def jvp(fun, primals, tangents):
    """Return fun(*primals) and its directional derivative along tangents."""
    inputs, spec = _inputs(primals)
    seeds = _seeds(tangents, spec, inputs)
    ys, dys, out = _forward(fun, inputs, spec, seeds)
    return tree_unflatten(out, ys), tree_unflatten(out, dys)


def _linearize(fun, primals, *, snapshot):
    inputs, spec = _inputs(primals)
    equations = []
    with trace("linearize") as frame:
        tangents = []
        for x in inputs:
            tangents.append(Linear(AbstractValue.from_value(x), frame, equations))
            equations.append(None)  # Input slot has no defining equation.
        ys, dys, out = _forward(fun, inputs, spec, tangents)
        outputs = [t.var if at_level(t, frame) else t for t in dys]

    if snapshot:
        # A reusable map may outlive mutations of the inputs or captured
        # tensors. Save only the coefficients used in the linear equations.
        saved = {}
        for eqn in equations[len(inputs) :]:
            for x in eqn.args:
                if isinstance(x, Tensor) and x not in saved:
                    saved[x] = x.copy()
            eqn.args = tuple(saved[x] if isinstance(x, Tensor) else x for x in eqn.args)

    value = tree_unflatten(out, ys)
    inputs = tuple(map(_Signature.of, inputs))
    ys = tuple(map(_Signature.of, ys))

    def pushforward(*tangents):
        values = _seeds(tangents, spec, inputs)
        for eqn in equations[len(inputs) :]:
            values.append(eqn.evaluate(values))
        return tree_unflatten(
            out, (values[t.slot] if isinstance(t, _Var) else t for t in outputs)
        )

    def pullback(cotangent):
        seeds = _seeds(cotangent, out, ys)
        grads = transpose(equations, outputs, seeds)
        return tree_unflatten(
            spec,
            (grads[i] if i in grads else _full(x, 0) for i, x in enumerate(inputs)),
        )

    return value, pushforward, pullback


def linearize(fun, *primals):
    """Return the value and a reusable linear map taking positional tangents."""
    value, pushforward, _ = _linearize(fun, primals, snapshot=True)
    return value, pushforward


def vjp(fun, *primals):
    """Return the value and a reusable pullback from output to input cotangents."""
    value, _, pullback = _linearize(fun, primals, snapshot=True)
    return value, pullback


def value_and_grad(fun, argnums=0):
    """Compute a scalar value and gradients for selected positional arguments."""
    multiple = isinstance(argnums, (tuple, list))
    indices = tuple(map(index, argnums)) if multiple else (index(argnums),)

    @wraps(fun)
    def wrapped(*args, **kwargs):
        if not indices or any(not -len(args) <= i < len(args) for i in indices):
            raise ValueError("argnums must select positional arguments")
        positions = tuple(i % len(args) for i in indices)
        if len(set(positions)) != len(positions):
            raise ValueError("argnums must be unique")

        def selected(*xs):
            values = list(args)
            for i, x in zip(positions, xs, strict=True):
                values[i] = x
            return fun(*values, **kwargs)

        primals = tuple(args[i] for i in positions)
        y, _, pullback = _linearize(selected, primals, snapshot=False)
        if not isinstance(y, (Tensor, Tracer)) or y.shape != ():
            raise TypeError("grad requires a scalar Tensor output")
        grads = pullback(_full(y, 1))
        return y, grads if multiple else grads[0]

    return wrapped


def grad(fun, argnums=0):
    """Differentiate a scalar Tensor function with respect to positional inputs."""
    both = value_and_grad(fun, argnums)

    @wraps(fun)
    def wrapped(*args, **kwargs):
        return both(*args, **kwargs)[1]

    return wrapped
