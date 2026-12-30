"""Storage-free inputs to the same native inference used by eager execution."""

from dataclasses import dataclass
from operator import index

from . import _native
from .tracing import Tracer, trace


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


class _Shape(Tracer):
    """Use only logical descriptors while interpreting a Tensor function."""

    __slots__ = ("_strides",)

    def __init__(self, data, frame, strides=None):
        super().__init__(data, frame)
        self._strides = strides

    @property
    def __arvon_aval__(self):
        return self.data.__arvon_aval__

    def _process(self, op, args, params):
        return _Shape(op.abstract_eval(*args, **params), self.frame)

    _custom = _process

    def _apply_view(self, name, _, params):
        layout = self.shape, self.dtype, self._strides
        shape, dtype, strides = _native._view(layout, name, *params)
        return _Shape(AbstractValue(shape, dtype), self.frame, strides)

    def astype(self, dtype):
        return _Shape(AbstractValue(self.shape, dtype), self.frame)

    def copy(self):
        return _Shape(self.data, self.frame)


def eval_shape(fn, *inputs):
    """Infer a pure Tensor function's output descriptors without running kernels."""

    def output(x):
        if isinstance(x, (tuple, list)):
            return type(x)(map(output, x))
        if isinstance(x, dict):
            return {key: output(value) for key, value in x.items()}
        return AbstractValue.from_value(x)

    with trace("eval_shape") as frame:
        args = (
            _Shape(
                AbstractValue.from_value(x),
                frame,
                x.strides if isinstance(x, _native.Tensor) else None,
            )
            for x in inputs
        )
        return output(fn(*args))
