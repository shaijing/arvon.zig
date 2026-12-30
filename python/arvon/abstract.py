"""Storage-free inputs to the same native inference used by eager execution."""

from dataclasses import dataclass
from operator import index

from . import _native
from .tracing import Tracer, trace
from .tree import tree_map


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
        if name == "scatter":
            (shape, _), _, hidden = params
            return _Shape(
                AbstractValue(self.shape[:hidden] + shape, self.dtype), self.frame
            )
        layout = self.shape, self.dtype, self._strides
        shape, dtype, strides = _native._view(layout, name, *params)
        return _Shape(AbstractValue(shape, dtype), self.frame, strides)

    def astype(self, dtype):
        return _Shape(AbstractValue(self.shape, dtype), self.frame)

    def copy(self):
        return _Shape(self.data, self.frame)


def eval_shape(fn, *inputs, **kwargs):
    """Infer a pure Tensor function's output tree without running kernels."""

    def lift(x):
        return _Shape(
            AbstractValue.from_value(x),
            frame,
            x.strides if isinstance(x, _native.Tensor) else None,
        )

    # Shared keyword parameters such as dim or keepdim are static.
    def keyword(x):
        if isinstance(x, (_native.Tensor, AbstractValue, Tracer)):
            return lift(x)
        return x

    with trace("eval_shape") as frame:
        result = fn(*tree_map(lift, inputs), **tree_map(keyword, kwargs))
        return tree_map(AbstractValue.from_value, result)
