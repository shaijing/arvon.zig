"""Interpreter-local, named, functional extensions to the static operator table."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from inspect import Parameter, signature
from types import MappingProxyType

from . import _native
from .abstract import AbstractValue
from .tracing import dispatch_custom, is_tracer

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

    def __post_init__(self):
        if (
            type(self.arity) is not int
            or self.arity < 1
            or type(self.version) is not int
            or self.version != 1
        ):
            raise ValueError("expected positive arity and schema version 1")


@dataclass(frozen=True, slots=True)
class _Kernel:
    name: str
    priority: int
    supports: object
    run: object


class CustomPrimitive:
    """An interpreter-local operator. Identity distinguishes reused names."""

    __slots__ = ("_infer", "_kernels", "_name", "_rules", "_schema")

    def __init__(self, name, schema, infer):
        self._name, self._schema, self._infer = name, schema, infer
        self._kernels, self._rules = {}, {}

    @property
    def name(self):
        return self._name

    @property
    def schema(self):
        return self._schema

    def _check(self, args=None):
        if _registered.get(self.name) is not self:
            raise RuntimeError(f"{self.name} has been unregistered")
        if args is not None and len(args) != self.schema.arity:
            raise TypeError(f"{self.name} expects {self.schema.arity} inputs")

    def get_rule(self, name):
        self._check()
        return self._rules.get(name)

    def register_meta(self, infer):
        """Attach a storage-free inference function to a decorated kernel."""
        self._check()
        if not callable(infer):
            raise TypeError("expected callable infer")
        if self._infer is not None:
            raise ValueError("duplicate meta rule")
        self._infer = infer
        return infer

    def register_batch(self, rule):
        """Attach a rule taking input values and their mapped axes."""
        register_rule(self, "batch", rule)
        return rule

    def register_jvp(self, rule):
        """Attach a rule returning the primal and its directional derivative."""
        register_rule(self, "jvp", rule)
        return rule

    def _output(self, args, params):
        infer = self._infer
        if infer is None:
            raise NotImplementedError(f"{self.name} has no meta rule")
        with _callback(self, "inference"):
            out = infer(*args, **params)
        if isinstance(out, dict):
            out = AbstractValue(**out)
        if not isinstance(out, AbstractValue) or out.weak_type:
            raise TypeError(
                "infer must return a strong AbstractValue or shape/dtype dict"
            )
        return out

    def abstract_eval(self, *args, **params):
        self._check(args)
        return self._output(tuple(map(AbstractValue.from_value, args)), params)

    def bind(self, *args, backend=None, **params):
        if backend == "meta":
            out = self.abstract_eval(*args, **params)
            return {"shape": out.shape, "dtype": out.dtype}
        self._check(args)
        if any(map(is_tracer, args)):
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
        # Snapshot callbacks before running user code. Unregistering during
        # inference invalidates future calls without aborting this execution.
        candidates = self._kernels.get(target)
        if not candidates:
            raise NotImplementedError(f"no {target} kernel for {self.name}")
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


def custom_op(name):
    """Decorate a CPU kernel. Positional parameters are Tensor inputs."""

    def decorate(kernel):
        parameters = signature(kernel).parameters.values()
        if any(p.kind == Parameter.VAR_POSITIONAL for p in parameters):
            raise TypeError("custom operators need a fixed number of inputs")
        arity = sum(
            p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
            for p in parameters
        )
        primitive = _register(name, CustomSchema(arity), None)
        try:
            register_kernel(primitive, "cpu", kernel)
        except BaseException:
            unregister(primitive)
            raise
        return primitive

    return decorate


def register_primitive(name, schema, infer):
    """Register a namespace::name with an abstract inference callback."""
    if not isinstance(schema, CustomSchema) or not callable(infer):
        raise TypeError("expected CustomSchema and callable infer")
    return _register(name, schema, infer)


def _register(name, schema, infer):
    if (
        not isinstance(name, str)
        or len(parts := name.split("::")) != 2
        or not all(part.isidentifier() for part in parts)
    ):
        raise ValueError("expected namespace::name")
    primitive = CustomPrimitive(name, schema, infer)
    if _registered.setdefault(name, primitive) is not primitive:
        raise ValueError(f"duplicate primitive {name}")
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
    primitive._check()
    if backend not in _native._backends:
        raise NotImplementedError(f"unsupported backend {backend}")
    current = primitive._kernels.get(backend, ())
    if any(k.name == name or k.priority == priority for k in current):
        raise ValueError("duplicate kernel name or priority")
    entries = (*current, _Kernel(name, priority, supports, kernel))
    primitive._kernels[backend] = tuple(sorted(entries, key=lambda k: -k.priority))


def register_rule(primitive, transform, rule):
    """Attach a batching or forward differentiation rule."""
    if transform not in ("batch", "jvp") or not callable(rule):
        raise ValueError("expected a callable batch or jvp rule")
    if primitive.get_rule(transform) is not None:
        raise ValueError(f"duplicate {transform} rule")
    primitive._rules[transform] = rule


def unregister(primitive):
    """Remove the named operator. In-flight calls retain their callbacks."""
    primitive._check()
    del _registered[primitive.name]
    primitive._kernels.clear()
    primitive._rules.clear()
    primitive._infer = None
