"""Metadata and invocation for built-in primitives."""

from dataclasses import dataclass
from types import MappingProxyType

from . import _native
from .abstract import AbstractValue
from .tracing import Tracer


@dataclass(frozen=True, slots=True)
class Primitive:
    """A native operator and its dispatch metadata."""

    name: str
    kind: str
    promotion: str = "standard"
    effects: str = "pure"
    alias: str = "fresh"
    autocast: str = "none"
    supports_out: bool = False
    supports_inplace: bool = False
    _coverage: tuple[tuple[str, str], ...] = ()

    slot: str | None = None
    arity: int = 1
    batch_rule: str = "forbidden"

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
        return AbstractValue(**self.bind(*args, backend="meta", **params))


primitives = MappingProxyType(
    {row[0]: Primitive(*row) for row in _native._primitives()}
)

# CPython numeric slot spellings differ from their Python special methods.
_SLOT_METHOD = {
    "add": "add",
    "subtract": "sub",
    "multiply": "mul",
    "true_divide": "truediv",
    "floor_divide": "floordiv",
    "matrix_multiply": "matmul",
    "negative": "neg",
    "absolute": "abs",
}


def _install_slot(op):
    name = _SLOT_METHOD[op.slot]
    if op.arity == 1:
        setattr(Tracer, f"__{name}__", lambda self: op(self))
    else:
        setattr(Tracer, f"__{name}__", lambda self, x: op(self, x))
        setattr(Tracer, f"__r{name}__", lambda self, x: op(x, self))


for _op in primitives.values():
    if _op.slot is not None:
        _install_slot(_op)
