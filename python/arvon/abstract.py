"""Storage-free inputs to the same native inference used by eager execution."""

from dataclasses import dataclass
from operator import index

from . import _native
from .tracing import Tracer, _axis, _dims, _reshape_dims, trace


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

    __slots__ = ()

    @property
    def __arvon_aval__(self):
        return self.data.__arvon_aval__

    def _process(self, op, args, params):
        return _Shape(op.abstract_eval(*args, **params), self.frame)

    _custom = _process

    def _view(self, shape):
        return _Shape(AbstractValue(shape, self.dtype), self.frame)

    def reshape(self, *shape):
        return self._view(_reshape_dims(self.shape, _dims(shape)))

    def permute(self, *dims):
        axes = tuple(_axis(i, self.ndim) for i in _dims(dims))
        if sorted(axes) != list(range(self.ndim)):
            raise ValueError("expected a permutation of all axes")
        return self._view(self.shape[i] for i in axes)

    def transpose(self, dim0, dim1):
        axes = list(range(self.ndim))
        i, j = _axis(dim0, self.ndim), _axis(dim1, self.ndim)
        axes[i], axes[j] = axes[j], axes[i]
        return self.permute(axes)

    @property
    def T(self):
        return self._view(self.shape[::-1])

    def unsqueeze(self, dim):
        i = _axis(dim, self.ndim + 1)
        return self._view((*self.shape[:i], 1, *self.shape[i:]))

    def squeeze(self, dim=None):
        if dim is None:
            return self._view(n for n in self.shape if n != 1)
        i = _axis(dim, self.ndim)
        return self._view(n for j, n in enumerate(self.shape) if i != j or n != 1)

    def broadcast_to(self, shape):
        shape = _native.broadcast_shapes(shape)
        if _native.broadcast_shapes(self.shape, shape) != shape:
            raise ValueError("incompatible broadcast shape")
        return self._view(shape)

    def expand(self, *shape):
        shape = _dims(shape)
        offset = len(shape) - self.ndim
        return self.broadcast_to(
            tuple(
                self.shape[i - offset] if n == -1 and i >= offset else n
                for i, n in enumerate(shape)
            )
        )

    def astype(self, dtype):
        return _Shape(AbstractValue(self.shape, dtype), self.frame)

    def copy(self):
        return self


def eval_shape(fn, *inputs):
    """Infer a pure Tensor function's output descriptors without running kernels."""

    def output(x):
        if isinstance(x, (tuple, list)):
            return type(x)(map(output, x))
        if isinstance(x, dict):
            return {key: output(value) for key, value in x.items()}
        return AbstractValue.from_value(x)

    with trace("eval_shape") as frame:
        args = (_Shape(AbstractValue.from_value(x), frame) for x in inputs)
        return output(fn(*args))
