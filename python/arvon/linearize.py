"""Primitive rules used when an enclosing transform must see the derivative.

Ordinary first-order AD uses the native graph. These rules dispatch operations
on the parent values so an enclosing trace can interpret the derivative too.
"""

from math import factorial, prod

from ._native import Tensor
from .tracing import (
    Tracer,
    at_level,
    current_transform,
    is_tracer,
    require_rule,
    trace,
    validate_result,
)


def enabled(fun):
    return (
        current_transform() is not None
        or hasattr(fun, "get_rule")
        or getattr(fun, "__arvon_traceable__", False)
    )


def _zero(x):
    if isinstance(x, Tensor) or is_tracer(x):
        return Tensor(0.0, x.dtype).expand(x.shape)
    return 0.0


def _detach(x, frame):
    # At top level the functional transform has its own graph. During nesting
    # even ordinary Tensor operands can be leaves of a native parent graph.
    return x if frame.level else x.detach().readonly()


def _outputs(y):
    return (tuple(y), type(y)) if isinstance(y, (tuple, list)) else ((y,), None)


def _pack(seq, kind):
    return kind(seq) if kind else seq[0]


def _validate(x, seed):
    if not (isinstance(seed, Tensor) or is_tracer(seed)) or seed.shape != x.shape:
        raise ValueError("transform rule returned an incompatible derivative")


def _values(args, frame):
    def unwrap(x):
        if at_level(x, frame):
            return x.data
        if not frame.level and isinstance(x, Tensor) and x.requires_grad:
            return x.detach()
        return x

    return tuple(unwrap(x) for x in args)


def _saved(values):
    # A reusable pullback can outlive changes to its captured tensors.
    # An outer tracer must see the copy so higher derivatives remain valid.
    return tuple(
        x.copy() if isinstance(x, Tensor) or is_tracer(x) else x for x in values
    )


def _invoke(op, values, params):
    if op.rule in {"unsupported", "analytic", "piecewise"}:
        raise NotImplementedError(f"{op.name} has no composable derivative rule")
    if op.kind == "reduction":
        # Preserve a rank-zero Tensor, even when the parent has no AD graph.
        if params.get("dim") is None:
            params["dim"] = ()
        elif isinstance(params["dim"], list):
            params["dim"] = tuple(params["dim"])
    return op(*values, **params)


def _convolve(op, a, b, k):
    y = op(a[0], b[k])
    for j in range(1, k + 1):
        y = y + op(a[j], b[k - j])
    return y


class _Series(Tracer):
    __slots__ = ("terms",)

    def __init__(self, data, frame, terms):
        super().__init__(data, frame)
        self.terms = terms

    def _terms(self, arg):
        if at_level(arg, self.frame):
            return arg.terms
        return (_zero(arg),) * len(self.terms)

    def _custom(self, primitive, args, params):
        rule = require_rule(primitive, self.frame.kind)
        expected = primitive.abstract_eval(*args, **params)
        values = _values(args, self.frame)
        rows = tuple(self._terms(x) for x in args)
        if self.frame.kind == "jvp":
            value, tangent = rule(values, tuple(row[0] for row in rows), **params)
            terms = (tangent,)
        else:
            # A local jet rule always consumes ordinary coefficients.
            value, terms = rule(values, rows, **params)
            terms = tuple(terms)
        validate_result(expected, value)
        if len(terms) != len(self.terms):
            raise ValueError("jet rule returned an incompatible order")
        for term in terms:
            validate_result(expected, term)
        return _Series(value, self.frame, terms)

    def _process(self, op, args, params):
        values = _values(args, self.frame)
        result = _invoke(op, values, params)
        series = [
            (value, *self._terms(x)) for x, value in zip(args, values, strict=True)
        ]
        out = [result]
        for k in range(1, len(self.terms) + 1):
            if op.rule == "linear":
                term = op(*(row[k] for row in series), **params)
            elif op.rule == "bilinear":
                term = _convolve(op, *series, k)
            elif op.rule == "square":
                x = series[0]
                term = _convolve(lambda u, v: u * v, x, x, k).sum(**params)
            elif op.rule == "quotient":
                x, y = series
                residual = x[k]
                for j in range(k):
                    residual = residual - out[j] * y[k - j]
                term = residual / y[0]
            else:
                raise NotImplementedError(f"no series rule for {op.name}")
            out.append(term)
        return _Series(result, self.frame, tuple(out[1:]))

    def _map(self, fn):
        return _Series(fn(self.data), self.frame, tuple(fn(x) for x in self.terms))

    def __getitem__(self, key):
        def take(x):
            y = x[key]
            return y if isinstance(y, Tensor) or is_tracer(y) else Tensor(y, x.dtype)

        return self._map(take)

    def reshape(self, *dims):
        return self._map(lambda x: x.reshape(*dims))

    def broadcast_to(self, shape):
        return self._map(lambda x: x.broadcast_to(shape))

    def expand(self, *dims):
        return self._map(lambda x: x.expand(*dims))

    def transpose(self, i, j):
        return self._map(lambda x: x.transpose(i, j))

    def permute(self, *dims):
        return self._map(lambda x: x.permute(*dims))

    @property
    def T(self):
        return self._map(lambda x: x.T)

    def unsqueeze(self, i):
        return self._map(lambda x: x.unsqueeze(i))

    def squeeze(self, i=None):
        return self._map(lambda x: x.squeeze() if i is None else x.squeeze(i))

    def astype(self, dtype):
        return self._map(lambda x: x.astype(dtype))

    def copy(self):
        return self._map(lambda x: x.copy())


def forward(fun, primals, rows, scaled, kind):
    order = len(rows[0])
    factors = [factorial(k + 1) if scaled else 1 for k in range(order)]
    with trace(kind) as frame:
        inputs = []
        for x, row in zip(primals, rows, strict=True):
            terms = tuple(
                _detach(t, frame) / factor if factor != 1 else _detach(t, frame)
                for t, factor in zip(row, factors, strict=True)
            )
            inputs.append(_Series(_detach(x, frame), frame, terms))
        outputs, structure = _outputs(fun(*inputs))
        values = _values(outputs, frame)
        derivatives = []
        for out in outputs:
            coeffs = out.terms if at_level(out, frame) else (_zero(out),) * order
            derivatives.append(
                tuple(
                    t * f if f != 1 else t for t, f in zip(coeffs, factors, strict=True)
                )
            )
    return _pack(values, structure), _pack(derivatives, structure)


def _unbroadcast(x, target):
    extra = x.ndim - len(target)
    axes = tuple(
        i
        for i, n in enumerate(x.shape)
        if i < extra or (target[i - extra] == 1 and n != 1)
    )
    if axes:
        x = x.sum(dim=axes, keepdim=True)
    return x.reshape(target) if x.shape != target else x


def _matmul_pull(g, x, y):
    left = x.ndim == 1
    right = y.ndim == 1
    if right:
        y = y.unsqueeze(-1)
        g = g.unsqueeze(-1)
    if left:
        x = x.unsqueeze(-2)
        g = g.unsqueeze(-2)
    dx = g @ y.transpose(-1, -2)
    dy = x.transpose(-1, -2) @ g
    return dx.squeeze(-2) if left else dx, dy.squeeze(-1) if right else dy


def _pull(op, g, args, params):
    x = args[0]
    if op.kind == "reduction":
        dims = params["dim"]
        if not isinstance(dims, (tuple, list)):
            dims = (dims,)
        dims = {d % x.ndim for d in dims} if dims and x.ndim else set(range(x.ndim))
        g = g.reshape(
            tuple(1 if i in dims else n for i, n in enumerate(x.shape))
        ).expand(x.shape)
        if op.name == "mean":
            g = g / prod(x.shape[i] for i in dims)
        elif op.rule == "square":
            g = g * (2 * x)
        return (g,)
    if op.name == "neg":
        return (-g,)
    y = args[1]
    if op.kind == "matmul":
        return _matmul_pull(g, x, y)
    if op.rule == "linear":
        return g, -g if op.name == "sub" else g
    if op.rule == "bilinear":
        return g * y, g * x
    if op.rule == "quotient":
        return g / y, -(g * x / y / y)
    raise NotImplementedError(f"no transpose rule for {op.name}")


class _Reverse(Tracer):
    __slots__ = ("slot", "tape")

    def __init__(self, data, frame, tape, slot):
        super().__init__(data, frame)
        self.tape, self.slot = tape, slot

    def _record(self, value, args, pull):
        parents = tuple(
            (x.slot, x.shape, x.dtype) if at_level(x, self.frame) else None
            for x in args
        )
        index = len(self.tape)
        self.tape.append((parents, pull))
        return _Reverse(value, self.frame, self.tape, index)

    def _custom(self, primitive, args, params):
        if self.frame.kind == "trans" and not primitive.schema.linear:
            raise ValueError("trans requires a linear custom primitive")
        rule = require_rule(primitive, "transpose")
        values = _values(args, self.frame)
        result = primitive.bind(*values, **params)
        values = _saved(values)

        def pull(cotangent):
            grads = tuple(rule(cotangent, *values, **params))
            for value, grad in zip(values, grads, strict=True):
                _validate(value, grad)
            return grads

        return self._record(result, args, pull)

    def _process(self, op, args, params):
        if self.frame.kind == "trans":
            active = [at_level(x, self.frame) for x in args]
            linear = (
                op.rule == "linear"
                or (op.rule == "bilinear" and not all(active))
                or (op.rule == "quotient" and not active[1])
            )
            if not linear:
                raise ValueError("trans requires a linear function")
        values = _values(args, self.frame)
        result = _invoke(op, values, params)
        if op.rule in {"bilinear", "square", "quotient"}:
            values = _saved(values)
        return self._record(result, args, lambda g: _pull(op, g, values, params))

    def reshape(self, *dims):
        shape = self.shape
        return self._record(
            self.data.reshape(*dims), (self,), lambda g: (g.reshape(shape),)
        )

    def broadcast_to(self, shape):
        return self._record(self.data.broadcast_to(shape), (self,), lambda g: (g,))

    def expand(self, *dims):
        return self._record(self.data.expand(*dims), (self,), lambda g: (g,))

    def transpose(self, i, j):
        return self._record(
            self.data.transpose(i, j), (self,), lambda g: (g.transpose(i, j),)
        )

    def permute(self, *dims):
        dims = (
            dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
        )
        inverse = sorted(range(self.ndim), key=lambda i: dims[i] % self.ndim)
        return self._record(
            self.data.permute(dims), (self,), lambda g: (g.permute(inverse),)
        )

    @property
    def T(self):
        return self.permute(*reversed(range(self.ndim)))

    def _reshape_like(self, value):
        shape = self.shape
        return self._record(value, (self,), lambda g: (g.reshape(shape),))

    def unsqueeze(self, i):
        return self._reshape_like(self.data.unsqueeze(i))

    def squeeze(self, i=None):
        return self._reshape_like(
            self.data.squeeze() if i is None else self.data.squeeze(i)
        )

    def copy(self):
        return self._record(self.data.copy(), (self,), lambda g: (g,))

    def astype(self, dtype):
        return self._record(self.data.astype(dtype), (self,), lambda g: (g,))


def reverse(fun, primals, linear):
    n = len(primals)
    tape = [None] * n
    with trace("trans" if linear else "vjp") as frame:
        inputs = [
            _Reverse(_detach(x, frame), frame, tape, i) for i, x in enumerate(primals)
        ]
        outputs, structure = _outputs(fun(*inputs))
        values = _values(outputs, frame)
        slots = tuple(y.slot if at_level(y, frame) else None for y in outputs)

    def pullback(cotangent):
        seeds = (
            tuple(cotangent) if isinstance(cotangent, (tuple, list)) else (cotangent,)
        )
        grads = [None] * len(tape)

        def add(i, g):
            grads[i] = g if grads[i] is None else grads[i] + g

        for i, y, g in zip(slots, values, seeds, strict=True):
            _validate(y, g)
            if i is not None:
                add(i, g)
        for i in range(len(tape) - 1, n - 1, -1):
            if grads[i] is None:
                continue
            parents, pull = tape[i]
            for parent, g in zip(parents, pull(grads[i]), strict=True):
                if parent is not None:
                    slot, shape, dtype = parent
                    g = _unbroadcast(g, shape)
                    add(slot, g if g.dtype == dtype else g.astype(dtype))
        return tuple(
            _zero(x) if grads[i] is None else grads[i] for i, x in enumerate(primals)
        )

    return _pack(values, structure), pullback
