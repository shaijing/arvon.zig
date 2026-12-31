# Sharing tensor data

Choose how to exchange data based on whether changes should be visible
to the original owner. A shared view keeps the source allocation alive.
Use `.copy()` for a snapshot. When sharing with another library,
[synchronize access](thread-safety.md#sharing-with-other-code) if any
participant can write to the allocation.

| Goal | API | Storage |
| --- | --- | --- |
| Copy values into Arvon | `Tensor(source)` | Independent, writable tensor |
| Borrow a CPU array | `Tensor.from_buffer(source)` | Same bytes and strides for a supported native format |
| Read bytes with another dtype | `a.view(dtype)` | Shared, subject to stride constraints |
| Convert numeric values | `a.astype(dtype)` | Independent, even for the same dtype |
| Expose CPU data to Python or NumPy | `memoryview(a)` or `np.asarray(a, copy=False)` | Shared for supported formats |
| Exchange CPU or CUDA data with another framework | `Tensor.from_dlpack(source)` or the consumer's `from_dlpack(a)` | Depends on the producer, permissions, and copy request |

## Python buffers

By default, `Tensor.from_buffer(source)` preserves the source shape
and byte strides. It accepts supported native-endian numeric formats,
including transposed arrays and negative strides. Standard numeric
buffers inherit the exporter's write permissions. Read-only buffers
and layouts where elements might overlap stay read-only.

Module reductions also accept multidimensional strided buffers directly.
The result is a CPU tensor. Empty sums and sums of squares are zero.

```python
from array import array
import arvon

values = array("q", [-3, 4])
assert arvon.sum(values).item() == 1
assert arvon.sum_squares(values).item() == 25
```

The buffer protocol uses `e` for `float16`, `Zf` for `complex64`, and
`Zd` for `complex128`. For BF16, use the [raw bit interface](#bf16-buffers).
Only CPU tensors expose Python buffers. Use [DLPack](#dlpack-and-pytorch)
for CUDA or transfer to CPU first.

### Reinterpreting bytes

`a.view(dtype)` preserves the offset and strides, including negative
strides, for equal-width dtypes. To change element width, the last axis
must be contiguous. Its byte count and the strides of all other axes
must be divisible by the new width.

`Tensor.from_buffer(source, dtype=None, count=-1, offset=0)` switches to
a one-dimensional byte range when you supply a dtype, a nondefault count,
or a nonzero offset. This requires C-contiguous source memory. A supplied
dtype interprets the raw bytes in native byte order, independent of the
source shape and format. Otherwise the source format supplies the dtype.

- `offset` counts bytes from the start of the source.
- `count` counts elements in the destination dtype. The default `-1`
  uses all remaining bytes.
- `bytes`, read-only exports, and raw buffers whose format cannot be
  established are treated as read-only.

```python
from array import array
from arvon import Tensor

raw = array("H", [0, 0x3F80, 0x4000])
a = Tensor.from_buffer(raw, dtype="bf16", offset=2, count=2)
assert a.tolist() == [1.0, 2.0]
assert a.view("uint16").tolist() == [0x3F80, 0x4000]
assert a.astype("uint16").tolist() == [1, 2]
raw[1] = 0x4040
assert a[0] == 3.0
```

### BF16 buffers

Python has no standard BF16 buffer format, so `memoryview(a)` raises
`BufferError` for a BF16 tensor. `a.bf16_bits()` exposes a shared
`uint16` view that preserves every bit. `Tensor.from_bf16_bits(raw)`
accepts a `uint16` tensor or native-endian `uint16` buffer.

```python
from array import array
from arvon import Tensor

raw = array("H", [0x3f80, 0x4000])
a = Tensor.from_bf16_bits(raw)
assert a.tolist() == [1.0, 2.0]
raw[0] = 0x4040
assert a[0] == 3.0
assert not memoryview(a.bf16_bits()).readonly
```

For raw NumPy access use `np.asarray(a.bf16_bits(), copy=False)`.
To work with the numeric values instead, convert to `a.astype("float32")`
first. See [BF16 rounding and promotion](tensors.md#bfloat16).

## NumPy

Install optional NumPy support with `uv sync --extra numpy` or
`python -m pip install '.[numpy]'`. Arvon uses Python's buffer protocol,
so building the extension requires no NumPy headers.

```python
import numpy as np
import arvon
from arvon import Tensor

source = np.arange(5, dtype=np.int64)
a = Tensor.from_buffer(source)    # Borrow the array.
snapshot = Tensor(source)         # Copy the values.
view = np.asarray(a, copy=False)  # Share the writable data.
assert np.shares_memory(source, view)
assert np.shares_memory(source, np.asarray(a[::-2], copy=False))
assert view.flags.writeable
assert not np.asarray(a.readonly(), copy=False).flags.writeable

source[0] = 10
assert a[0] == view[0] == 10
assert snapshot[0] == 0
assert a.sum().item() == arvon.sum(source).item() == 20
view[1] = 42
assert source[1] == a[1] == 42
```

Deleting the original variable leaves the borrowed memory alive as long
as a view needs it. Avoid concurrent reads and writes to shared storage
and never force a resize with `resize(refcheck=False)` while it is
borrowed. NumPy can also borrow Arvon-owned CPU tensors and strided
slices when it supports their buffer formats.

## DLPack and PyTorch

`Tensor.from_dlpack(source)` imports multidimensional CPU and CUDA
tensors or a single-use DLPack capsule. It preserves strides and releases
the borrowed resource after the last view is destroyed. BF16 transfers
can keep their original precision without NumPy. The example requires
PyTorch, an optional dependency.

```python
import torch
from arvon import Tensor

t = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
a = Tensor.from_dlpack(t[::2])
t[0] = 4
assert a.tolist() == [4.0, 3.0]
out = torch.from_dlpack(a)
assert out.dtype == torch.bfloat16
if a.writable:
    out[0] = 0
    assert a[0] == t[0].item() == 0.0
```

Imports honor the read-only flag in DLPack 1.0. Arvon treats legacy
capsules that lack write information and zero-stride views with repeated
addresses as read-only.

| Export request | Behavior |
| --- | --- |
| Default | Share a writable tensor with compatible nonnegative strides. Copy read-only or reversed views. |
| `copy=True` | Allocate an independent result. |
| `copy=False` | Require sharing. The consumer must support the strides and permissions. Read-only sharing requires DLPack 1.0. Legacy read-only requests raise `BufferError`. |

Keep the default copy behavior for read-only or reversed views when
exporting to PyTorch. In particular, PyTorch 2.10 can write through a
read-only DLPack view. For CUDA, see [stream handoff](cuda.md#dlpack-handoff)
before passing stream identifiers or consuming a capsule directly.
Metal tensors currently require an explicit CPU transfer for DLPack.
