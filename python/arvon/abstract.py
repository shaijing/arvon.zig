"""Storage-free inputs to the same native inference used by eager execution."""

from dataclasses import dataclass
from operator import index

from . import _native


@dataclass(frozen=True, slots=True)
class AbstractValue:
    """Logical shape, native dtype and optional weak scalar precision."""

    shape: tuple[int, ...]
    dtype: str
    weak_type: bool = False

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(index(d) for d in self.shape))
        if type(self.weak_type) is not bool:
            raise TypeError("weak_type must be bool")
        dtype = _native._normalize_aval(self.__arvon_aval__)
        object.__setattr__(self, "dtype", dtype)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def __arvon_aval__(self):
        return self.shape, self.dtype, self.weak_type

    @classmethod
    def from_value(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, _native.Tensor):
            return cls(value.shape, value.dtype)
        if hasattr(value, "__arvon_aval__"):
            return cls(*value.__arvon_aval__)
        if isinstance(value, (int, float, complex)):
            return cls((), type(value), True)
        raise TypeError("expected Tensor, scalar or abstract value")
