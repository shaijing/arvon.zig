"""Metadata and invocation for built-in primitives."""

from dataclasses import dataclass
from types import MappingProxyType

from . import _native
from .abstract import AbstractValue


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
