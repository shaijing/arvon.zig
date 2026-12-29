"""Functional transformations over the native primitive registry and linearization."""

from dataclasses import dataclass
from types import MappingProxyType

from . import _native, linearize
from ._native import Tensor
from .tracing import current_transform, is_tracer, trace


@dataclass(frozen=True, slots=True)
class Primitive:
    """A native operator, its shape/batching family and local differential."""

    name: str
    kind: str
    rule: str
    promotion: str = "standard"
    effects: str = "pure"
    alias: str = "fresh"
    autocast: str = "none"
    supports_out: bool = False
    supports_inplace: bool = False
    _coverage: tuple[tuple[str, str], ...] = ()

    @property
    def coverage(self):
        """Declared backend coverage, independent of runtime availability."""
        return MappingProxyType(dict(self._coverage))

    def bind(self, *args, **params):
        if self.kind == "mutation":
            raise TypeError("mutation is not a functional primitive")
        return getattr(_native, self.name)(*args, **params)

    __call__ = bind

    def abstract_eval(self, *args, **params):
        return self.bind(*args, backend="meta", **params)


primitives = MappingProxyType(
    {row[0]: Primitive(*row) for row in _native._primitives()}
)


def _real(x):
    if not (isinstance(x, Tensor) or is_tracer(x)) or x.dtype not in (
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ):
        raise TypeError("differentiation requires real floating Tensors")
    return x


def _zero(x):
    return Tensor(0.0, x.dtype).expand(x.shape).copy()


def _tuple(xs):
    return (xs,) if isinstance(xs, Tensor) or is_tracer(xs) else tuple(xs)


def _trace(fun, primals, kind):
    # Separate leaves even for f(x, x), without changing the user's .grad.
    inputs = tuple(_real(x).detach().readonly().requires_grad_() for x in primals)
    if not inputs:
        raise ValueError("at least one primal is required")
    with trace(kind):
        output = fun(*inputs)
    if isinstance(output, (tuple, list)):
        return inputs, tuple(map(_real, output)), type(output)
    return inputs, (_real(output),), None


def _pack(values, structure):
    return structure(values) if structure else values[0]


def _check(x, seed):
    if _real(seed).shape != x.shape:
        raise ValueError("derivative seed must match the corresponding Tensor shape")


def jet(fun, primals, series, factorial_scaled=True):
    """Return f(x) and its positive-order Taylor terms, one series per input.

    By default both input and output terms are derivatives. With
    factorial_scaled=False they are ordinary power-series coefficients.
    """
    return _forward(fun, primals, series, factorial_scaled, "jet")


def _forward(fun, primals, series, factorial_scaled, kind):
    primals = _tuple(primals)
    terms = tuple(tuple(row) for row in series)
    if len(primals) != len(terms) or not terms or not terms[0]:
        raise ValueError("provide one nonempty series per primal")
    order = len(terms[0])
    if factorial_scaled and order > 170:
        raise ValueError("factorial-scaled jets support at most 170 orders")
    for x, row in zip(primals, terms, strict=True):
        if len(row) != order:
            raise ValueError("all series must have equal order")
        for seed in row:
            _check(_real(x), seed)
    if linearize.enabled(fun):
        return linearize.forward(fun, primals, terms, factorial_scaled, kind)
    seeds = tuple(t for row in terms for t in row)
    inputs, outputs, structure = _trace(fun, primals, kind)
    series_out = [
        _native._transform(y, inputs, seeds, order, factorial_scaled)
        if y.requires_grad
        else tuple(_zero(y) for _ in range(order))
        for y in outputs
    ]
    return _pack([y.detach() for y in outputs], structure), _pack(series_out, structure)


def jvp(fun, primals, tangents):
    """Evaluate a function and push the given tangent vectors through it."""
    value, series = _forward(
        fun, primals, [(t,) for t in _tuple(tangents)], True, "jvp"
    )
    if isinstance(value, Tensor) or is_tracer(value):
        return value, series[0]
    return value, type(value)(row[0] for row in series)


def _reverse(fun, primals, linear):
    if not primals:
        raise ValueError("at least one primal is required")
    if linearize.enabled(fun):
        return linearize.reverse(fun, tuple(map(_real, primals)), linear)
    inputs, outputs, structure = _trace(fun, primals, "trans" if linear else "vjp")

    def pullback(cotangent):
        if current_transform() is not None:
            raise NotImplementedError("use traceable(fun) to trace a saved pullback")
        seeds = _tuple(cotangent)
        if len(seeds) != len(outputs):
            raise ValueError("provide one cotangent per output")
        result = None
        for y, seed in zip(outputs, seeds, strict=True):
            _check(y, seed)
            if not y.requires_grad:
                continue
            grads = _native._transform(y, inputs, (seed,), 0, linear)
            result = (
                grads
                if result is None
                else tuple(a + b for a, b in zip(result, grads, strict=True))
            )
        return result if result is not None else tuple(map(_zero, inputs))

    return _pack([y.detach() for y in outputs], structure), pullback


def vjp(fun, *primals):
    """Return f(x) and a reusable pullback, without accumulating .grad."""
    return _reverse(fun, primals, False)


def trans(fun, *primals):
    """Transpose a real linear function using example input shapes and dtypes."""
    zeros = tuple(_zero(_real(x)) for x in primals)
    value, pullback = _reverse(fun, zeros, True)
    for y in _tuple(value):
        while is_tracer(y):
            y = y.data
        if y.numel() and y.detach().abs().max() != 0:
            raise ValueError("trans requires a linear function with zero intercept")
    return pullback


linear_transpose = trans
