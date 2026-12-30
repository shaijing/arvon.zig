"""Interpreter-local, named, functional extensions to the static operator table."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType

from . import _native
from .abstract import AbstractValue
from .tracing import dispatch_custom, is_tracer

_catalog = _native._new_registry()
_registered = {}
custom_primitives = MappingProxyType(_registered)
_active = ContextVar("arvon_custom_callbacks", default=())


@contextmanager
def _callback(primitive, phase):
    # Rules can bind the same primitive on a parent trace. Only repeated
    # inference or kernel execution in one callback chain is a cycle.
    active = _active.get()
    key = primitive, phase
    if key in active:
        raise RuntimeError(f"cyclic custom {phase} for {primitive.name}")
    token = _active.set((*active, key))
    try:
        yield
    finally:
        _active.reset(token)


@dataclass(frozen=True, slots=True)
class CustomSchema:
    """Version 1 takes positional tensors and returns one fresh tensor."""

    arity: int
    version: int = 1
    linear: bool = False

    def __post_init__(self):
        if (
            type(self.arity) is not int
            or self.arity < 1
            or type(self.version) is not int
            or self.version != 1
            or type(self.linear) is not bool
        ):
            raise ValueError("expected positive arity and schema version 1")


@dataclass(frozen=True, slots=True)
class _Kernel:
    name: str
    priority: int
    supports: object
    run: object


class CustomPrimitive:
    """The native id protects stale handles when the same name is reused."""

    __slots__ = ("_id", "_infer", "_kernels", "_name", "_rules", "_schema")

    def __init__(self, name, schema, infer):
        self._name, self._schema, self._infer = name, schema, infer
        self._kernels, self._rules = {}, {}
        self._id = _native._custom(
            _catalog, "primitive", name, schema.version, schema.arity
        )

    @property
    def name(self):
        return self._name

    @property
    def schema(self):
        return self._schema

    def _command(self, command, field="", arity=None):
        return _native._custom(
            _catalog,
            command,
            self.name,
            self._id,
            self.schema.arity if arity is None else arity,
            field,
        )

    def get_rule(self, name):
        self._command("acquire")
        return self._rules.get(name)

    def _output(self, args, params):
        with _callback(self, "inference"):
            out = self._infer(*args, **params)
        if isinstance(out, dict):
            out = AbstractValue(**out)
        if not isinstance(out, AbstractValue) or out.weak_type:
            raise TypeError(
                "infer must return a strong AbstractValue or shape/dtype dict"
            )
        return out

    def abstract_eval(self, *args, **params):
        _lease = self._command("acquire", arity=len(args))
        out = self._output(tuple(map(AbstractValue.from_value, args)), params)
        return {"shape": out.shape, "dtype": out.dtype}

    def bind(self, *args, backend=None, **params):
        if backend == "meta":
            return self.abstract_eval(*args, **params)
        if any(map(is_tracer, args)):
            _lease = self._command("acquire", arity=len(args))
            if backend is not None:
                raise TypeError("custom transforms use the input device")
            return dispatch_custom(self, args, params)
        if not args or not all(isinstance(x, _native.Tensor) for x in args):
            raise TypeError("custom primitive inputs must be tensors")
        device = args[0].device
        target = device.partition(":")[0]
        if backend not in (None, "auto", target) or any(
            x.device != device for x in args
        ):
            raise ValueError("custom operator device mismatch")
        if any(x.requires_grad for x in args):
            raise TypeError(
                "differentiate the custom primitive directly or wrap its caller with arvon.traceable"
            )
        _lease = self._command("acquire", target, len(args))
        # Snapshot callbacks before running user code. Unregistering during
        # inference invalidates future calls without aborting this execution.
        candidates = self._kernels[target]
        inputs = tuple(map(AbstractValue.from_value, args))
        out = self._output(inputs, params)
        with _callback(self, "kernel"):
            for kernel in candidates:
                if kernel.supports is not None and not kernel.supports(
                    *inputs, **params
                ):
                    continue
                value = kernel.run(*args, **params)
                if not isinstance(value, _native.Tensor):
                    raise TypeError("custom kernel must return a Tensor")
                if value.device != device or AbstractValue.from_value(value) != out:
                    raise ValueError("custom result disagrees with inference or device")
                return _native._check_custom_result(value, *args)
        raise NotImplementedError(f"no matching {target} kernel for {self.name}")

    __call__ = bind


def register_primitive(name, schema, infer):
    """Register a namespace::name with an abstract inference callback."""
    if not isinstance(schema, CustomSchema) or not callable(infer):
        raise TypeError("expected CustomSchema and callable infer")
    if (
        not isinstance(name, str)
        or len(parts := name.split("::")) != 2
        or not all(part.isidentifier() for part in parts)
    ):
        raise ValueError("expected namespace::name")
    primitive = CustomPrimitive(name, schema, infer)
    _registered[name] = primitive
    return primitive


def register_kernel(
    primitive, backend, kernel, *, name=None, priority=0, supports=None
):
    """Register a kernel. Higher priorities are tried first, before executing."""
    if not callable(kernel) or (supports is not None and not callable(supports)):
        raise TypeError("expected callable kernel and optional predicate")
    if type(priority) is not int:
        raise TypeError("priority must be an integer")
    name = name or getattr(kernel, "__name__", None)
    if not isinstance(name, str) or not name:
        raise ValueError("kernel name is required")
    current = primitive._kernels.get(backend, ())
    if any(k.name == name or k.priority == priority for k in current):
        raise ValueError("duplicate kernel name or priority")
    entries = (*current, _Kernel(name, priority, supports, kernel))
    primitive._command("kernel", backend)
    primitive._kernels[backend] = tuple(sorted(entries, key=lambda k: -k.priority))


def register_rule(primitive, transform, rule):
    """Attach a local jvp, transpose, batch or jet rule."""
    if transform not in ("jvp", "transpose", "batch", "jet") or not callable(rule):
        raise ValueError("expected a callable jvp, transpose, batch or jet rule")
    primitive._command("rule", transform)
    primitive._rules[transform] = rule


def unregister(primitive):
    """Remove the named operator. In-flight calls retain their callbacks."""
    primitive._command("unregister")
    del _registered[primitive.name]
    primitive._kernels.clear()
    primitive._rules.clear()
    primitive._infer = None
