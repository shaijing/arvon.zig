# Arvon

Arvon is a multidimensional tensor library for CPython, written in Zig.
It supports strided views, broadcasting, reductions, matrix multiplication,
mixed precision, and functional automatic differentiation in Python.
The CPU backend has no required Python dependencies.
CUDA on Linux and Metal on macOS support a subset of operations and dtypes.

## Install

Arvon supports regular and [free-threaded](docs/thread-safety.md) CPython
3.13, 3.14, and 3.15. Building from source requires the matching Python
development headers and Zig 0.17.1 on your `PATH`.

```sh
python -m pip install .
```

For an editable install, run `uv sync` and use `.venv/bin/python`.
The checkout defaults to regular 3.13. Use `uv sync --python 3.15` for
regular 3.15 or `uv sync --python 3.15t` for the free-threaded build.
You can also install a [compatible wheel](docs/development.md#install-a-wheel)
without Zig.

| Optional support | Install from the checkout |
| --- | --- |
| NumPy interoperability | `python -m pip install '.[numpy]'` |
| CUDA 12.6 or later in the 12.x series | `python -m pip install '.[cuda12]'` |
| CUDA 13.x | `python -m pip install '.[cuda13]'` |

Choose one CUDA major version and use a compatible NVIDIA driver.
Metal uses the system frameworks on macOS.
CPU matrix multiplication uses Zig by default. Set `ARVON_BLAS=auto`
to [load an optional BLAS library at runtime](docs/performance.md#optional-cpu-blas).

## Quick start

Compute a weighted score for each row and add a scalar bias.

```python
import arvon as z

x = z.Tensor([[1, 2, 3], [4, 5, 6]], dtype="float32")
weights = z.Tensor([2, 0, 1], dtype="float32")
scores = x @ weights + 1

assert scores.shape == (2,)
assert scores.tolist() == [6, 15]
assert scores.mean().item() == 10.5
```

A full reduction returns a scalar tensor. Use `.item()` to read its Python
value. To run on an accelerator, move both inputs with `.cuda()` or
`.metal()` before multiplying. Results stay on the input device.

Differentiate a scalar loss with respect to the weights. The Python
transform uses the same tensor operations as the forward computation.

```python
def loss(w):
    return (x @ w + 1).mean()


value, gradient = z.value_and_grad(loss)(weights)
assert value.item() == 10.5
assert gradient.tolist() == [2.5, 3.5, 4.5]
```

## Documentation

| Guide | Topics |
| --- | --- |
| [Tensor guide](docs/tensors.md) | Indexing, views, broadcasting, dtypes, mutation, and devices |
| [Interoperability](docs/interop.md) | Python buffers, NumPy, DLPack, and PyTorch |
| [Operators and transforms](docs/op.md) | Dispatch, [automatic differentiation](docs/op.md#automatic-differentiation), `eval_shape`, `vmap`, autocast, and custom primitives |
| [CUDA](docs/cuda.md) | Setup, supported operations, streams, memory, graphs, and the Zig runtime |
| [Performance](docs/performance.md) | CPU memory, threading, matrix multiplication, and benchmarks |
| [Development](docs/development.md) | Building, testing, source layout, and packaging |
