"""Reusable functions that decompose into ordinary primitive calls."""

from functools import update_wrapper

from .abstract import eval_shape


class Composite:
    """A pure decomposition. Transforms see the operations in its body."""

    def __init__(self, fn):
        update_wrapper(self, fn)
        self.name = fn.__name__

    def bind(self, *inputs, **params):
        return self.__wrapped__(*inputs, **params)

    __call__ = bind

    def abstract_eval(self, *inputs, **params):
        return eval_shape(lambda *xs: self.bind(*xs, **params), *inputs)


def composite(fn):
    """Decorate a Tensor function without registering a kernel or batch rule."""
    return Composite(fn)


@composite
def square(x):
    """Multiply a Tensor by itself elementwise."""
    return x * x


@composite
def mean_square(x, dim=None, keepdim=False):
    """Reduce squared elements over the specified dimensions."""
    return square(x).mean(dim=dim, keepdim=keepdim)
