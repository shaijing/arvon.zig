# Tensor guide

An Arvon `Tensor` holds a regular grid of numbers with one dtype and a
device. Most examples here run on the CPU. See [devices](#devices) for
CUDA and Metal support.

- [Create a tensor](#create-a-tensor)
- [Indexing and views](#indexing-and-views)
- [Broadcasting](#broadcasting), [reductions and matrix multiplication](#reductions-and-matrix-multiplication)
- [Output buffers](#output-buffers) and [in-place updates](#in-place-updates)
- [Dtypes and conversions](#dtypes-and-conversions), including [BF16](#bfloat16) and [complex numbers](#complex-numbers)

## Create a tensor

`Tensor(data, dtype=None)` accepts numbers, lists, tuples, ranges,
generators, other numeric iterables, and compatible buffers. Nested
sequences must be rectangular. Ranks range from zero to 32.
`Tensor(5)` is a scalar, `Tensor([5])` is a vector of length one, and
`Tensor()` is empty.

```python
import arvon
from arvon import Tensor

a = Tensor([1, 2, 3])
b = Tensor(range(3))
assert (a + b).tolist() == [1, 3, 5]
assert (10 - 2 * a).tolist() == [8, 6, 4]
assert (a // 2).tolist() == [0, 1, 1]
assert a[-1] == 3 and list(a[::-1]) == [3, 2, 1]
assert (a.min().item(), a.max().item(), a.mean().item()) == (1, 3, 2.0)
assert a.sum().item() == arvon.sum(a).item() == 6
assert a.sum_squares().item() == 14
view = memoryview(a)
assert not view.readonly and view.format == "q"
```

The constructor copies its input into writable storage. Reuse a tensor
across calls to avoid repeated conversions. To borrow existing storage,
see [buffers and DLPack](interop.md).

## Indexing and views

`shape` and `size()` give the dimensions. `ndim` and `dim()` give the rank.
`numel()` counts all logical elements. `len(t)` gives the length of the
first axis and raises for a scalar.

```python
from arvon import Tensor

a = Tensor([[1, 2, 3], [4, 5, 6]])
assert a.shape == a.size() == (2, 3)
assert a.ndim == a.dim() == 2
assert len(a) == 2 and a.numel() == 6
assert a.strides == (24, 8)   # Bytes
assert a.stride() == (3, 1)   # Elements
assert a[1, -1] == 6
assert a[:, 1].tolist() == [2, 5]
assert a[None, ..., 1:].shape == (1, 2, 2)

b = a.transpose(0, 1)
b[1, 0] = 20
assert a[0, 1] == 20
assert b.T.tolist() == a.tolist()
assert not b.is_contiguous()
assert b.contiguous().is_contiguous()
```

Combine integer indices, slices with positive or negative steps, `...`,
and `None`. Full integer indexing returns a Python scalar. Iterating a
multidimensional tensor yields subviews along axis zero. Boolean masks
and index arrays are unsupported. `item()` extracts the sole element of
a one-element tensor.

| Operation | Effect |
| --- | --- |
| `view(2, -1)` or `view((2, -1))` | Change shape while sharing storage. Raises `ValueError` for incompatible strides. |
| `reshape(2, -1)` | Change shape, copying if needed. Both reshape and view allow one inferred dimension. |
| `view("float32")` | [Reinterpret bytes](interop.md#reinterpreting-bytes) as a different dtype. |
| `transpose(i, j)`, `permute(*dims)`, `.T` | Swap two axes, specify an axis order, or reverse all axes. |
| `squeeze()`, `unsqueeze(dim)` | Remove size-one axes or insert a singleton axis. |
| `flatten(start_dim=0, end_dim=-1)` | Collapse a consecutive range of axes. |
| `contiguous()`, `copy()` | Obtain a contiguous layout or force an independent copy. |

### Storage and offsets

A slice keeps the entire underlying allocation alive. Copy a small slice
if you want to release a large parent tensor. Chained slices still point
to their root through `base`.

```python
from arvon import Tensor

a = Tensor(range(10))
b = a[1::2][::-1]
assert b.tolist() == [9, 7, 5, 3, 1]
assert b.base is a
assert b.shape == (5,) and b.strides == (-16,)
assert b.offset == 72  # The first element is 9 * 8 bytes from the origin.
assert b.nbytes == 40  # Five logical elements, eight bytes each.
assert memoryview(b).strides == (-16,)
assert b.sum().item() == 25
c = b.copy()
assert c.base is None and c.strides == (8,)
```

For slices and dtype views, `base` is the root tensor. A root borrowing
a Python buffer points to the exporter. Owned roots and DLPack roots
have `base is None`. The byte position for index `idx` is
`offset + sum(i * s for i, s in zip(idx, strides))`. `itemsize` comes
from the dtype and `nbytes` counts logical bytes, including repeated
elements. These properties are read-only. See [layout and storage](op.md#tensor-layout-and-storage)
for the corresponding Zig types.

## Broadcasting

Arvon aligns shapes from the right and treats missing leading axes as
size one. At each position the sizes must match or one must be one.
For example, `(0, 1)` and `(1, 3)` broadcast to `(0, 3)`. Incompatible
shapes raise `ValueError`. Assignment and in-place updates must fit the
existing destination.

```python
import arvon as z

x = z.Tensor([[1], [2]])
y = z.Tensor([10, 20, 30])
assert z.broadcast_shapes(x.shape, y.shape, ()) == (2, 3)
a, b = z.broadcast_tensors(x, y)
assert (a + b).tolist() == [[11, 21, 31], [12, 22, 32]]
assert x.expand_as(b).shape == x.expand(-1, 3).shape
assert not z.broadcast_to(y, (2, 3)).writable
```

- `broadcast_shapes(*shapes)` accepts integers, sequences of dimensions,
  and the scalar shape `()`. It calculates sizes without allocating data.
- `broadcast_tensors(*tensors)` returns a tuple with the common shape,
  preserving each tensor's device and dtype. An input already at that
  shape can be reused. Expanded axes have zero stride. Views with repeated
  addresses are read-only.
- `expand_as(other)` uses the other tensor's shape. In `expand`, `-1`
  keeps the size of an existing axis. New leading axes need explicit sizes.
- `broadcast_to(x, shape)` and `x.broadcast_to(shape)` produce read-only
  views with nonnegative dimensions. `broadcast_arrays(*arrays)` also
  accepts numbers and lists. Use `.copy()` for writable storage.

## Reductions and matrix multiplication

`sum`, `sum_squares`, `mean`, `min`, and `max` return tensors. A full
reduction produces a rank-zero tensor on the same device, ready for use
in another operation. Call `.item()` for a Python number. Use `dim` for
one axis or a tuple of axes, including negative indices. `keepdim=True`
leaves each reduced dimension at size one. Minimum and maximum return
values only.

```python
from arvon import Tensor

x = Tensor(range(24)).reshape(2, 3, 4)
y = x + Tensor([10, 20, 30, 40])
assert y[0, 0].tolist() == [10, 21, 32, 43]
assert x.sum(dim=-1).tolist() == [[6, 22, 38], [54, 70, 86]]
assert x.mean(dim=(0, 2), keepdim=True).shape == (1, 3, 1)
assert (x @ x.transpose(-2, -1)).shape == (2, 3, 3)
assert (Tensor([1, 2]) @ Tensor([3, 4])).item() == 11
```

Sums and sums of squares over an empty axis are zero. Minimum, maximum,
and mean over an empty set raise `ValueError`. Integer sums use a checked
64-bit result and integer means use `float64`. Floating reductions round
to the output dtype. For example, adding two `float16` values of 65504
produces infinity in `float16`. Cast to `float32` before summing for
greater range.

`@` and `matmul` support vector dot products, matrix-vector products,
matrix multiplication, and broadcasting over batch dimensions. A dot
product returns a scalar tensor. Integer products check for overflow
where supported. Half and BF16 matrix products accumulate in FP32.
See [mixed precision](op.md#mixed-precision) to round FP32 inputs before
multiplication.

## Output buffers

Operators, methods, and module functions follow the same promotion and
broadcasting rules. For instance, `x + y`, `x.add(y)`, and `z.add(x, y)`
compute the same result. Methods and module functions accept keyword-only
`out=` and `backend=` arguments. See the [operation list](op.md#primitive-registry).

```python
import arvon

x = arvon.Tensor([[1], [2]], "float32")
y = arvon.Tensor([3, 4], "float32")
assert x.add(y, backend="meta") == {"shape": (2, 2), "dtype": "float32"}
out = arvon.Tensor([[0, 0], [0, 0]], "float32")
assert arvon.add(x, y, out=out) is out
assert out.tolist() == [[4, 5], [5, 6]]
assert out.neg_() is out
assert (-out).sum().item() == 20
```

Use `backend="meta"` to get shape and dtype without computing values.
This mode cannot accept `out=` or detect errors that depend on the data.
For a real call, the output must match the inferred shape and dtype,
be writable, and have no internal overlap. A scalar reduction can use
a rank-zero output. Strided outputs are supported.

If an output overlaps an input, Arvon can stage the computation and
write back on success. `z.explain(..., out=out)["staged"]` reports
that decision for the supplied layout. A device error after a direct
launch can leave a partially updated destination.
See [output aliasing](op.md#outputs-and-aliasing).

## In-place updates

Index and slice assignments modify the original storage. The right side
can be a scalar, sequence, or tensor broadcastable to the target view.
Overlapping assignments read the old values first. Elements cannot
be deleted.

```python
from arvon import Tensor

a = Tensor([1, 2, 3, 4])
b = a[::-2]
b.fill_(10)
assert a.tolist() == [1, 10, 3, 10]
a[1:] = a[:-1]
assert a.tolist() == [1, 1, 10, 3]
a[::2] += 2
assert a.tolist() == [3, 1, 12, 3]

r = a.readonly()
assert not r.writable and memoryview(r).readonly
a[0] = 42
assert r[0] == 42
a.setflags(write=False)
assert not a.writeable
a.writable = True
```

`writable` and `writeable` are aliases. `setflags(write=False)` or
`writable = False` disables writing through the current object. A view
created with write permission can restore that permission. Slices, dtype
views, and complex components inherit their permission limit at creation.
Changing the parent later leaves existing views and exported buffers
unchanged. `readonly()` creates a permanently read-only view that still
sees changes from other writers. Use `copy()` for a snapshot.

Unary and binary methods have in-place variants ending in `_`. For
example, `add_`, `sub_`, `mul_`, `div_`, and `floor_div_` correspond to
`+=`, `-=`, `*=`, `/=`, and `//=`. These methods keep the destination
storage and dtype and return the original tensor. `fill_` writes a
scalar, `zero_` clears the tensor, and `copy_` assigns new values.

An integer tensor can use `//=`. Using `/=` would store a floating
result in integer storage and raises `TypeError`. In-place operations
also reject complex results for real outputs. Checked integer overflow,
integer floor division by zero, and failed assignment conversions leave
the destination unchanged.

## Dtypes and conversions

Without an explicit dtype, a boolean sequence gives `bool`, an integer
or empty sequence gives `int64`, Python floats give `float64`, and Python
complex values give `complex128`. Supported tensors, NumPy arrays, and
standard-library buffers retain their element type when copied.

| Family | Names | Bytes per element, in order |
| --- | --- | --- |
| Boolean | `bool` | 1 |
| Signed integers | `int8`, `int16`, `int32`, `int64` | 1, 2, 4, 8 |
| Unsigned integers | `uint8`, `uint16`, `uint32`, `uint64` | 1, 2, 4, 8 |
| Floating point | `float16`, `bfloat16`, `float32`, `float64` | 2, 2, 4, 8 |
| Complex | `complex64`, `complex128` | 8, 16 |

You can pass a name, the Python types `int`, `float`, `complex`, or `bool`,
a supported NumPy scalar type, or a native-endian `np.dtype`. The
`dtype` property returns the canonical string. `astype(dtype)` converts
values and always creates an independent tensor. Float-to-integer casts
truncate toward zero. Out-of-range values, infinities, and NaNs raise
`OverflowError` on integer conversion. Reducing precision can round.

```python
from arvon import Tensor

a = Tensor([1, 2, 3], dtype="int16")
b = Tensor([0.5, 1.5, 2.5], dtype="float32")
assert a.nbytes == 6 and b.nbytes == 12
assert (a + b).dtype == "float32"
assert (a + b).tolist() == [1.5, 3.5, 5.5]
assert (a / 2).tolist() == [0.5, 1.0, 1.5]
assert b[::-1].strides == (-4,)
assert b.astype("int32").tolist() == [0, 1, 2]
```

### Promotion and arithmetic

- `int16 + uint16` gives `int32`. Both `float32 + int32` and
  `int64 + uint64` give `float64`. The latter can lose integer precision.
  A Python integer usually preserves the tensor dtype. Combining an
  integer tensor with a Python float gives `float64`. See [weak scalars](op.md#broadcasting-and-type-promotion).
- Boolean addition and multiplication implement logical OR and AND.
  Boolean subtraction is unsupported. A boolean sum counts true values.
  Integer overflow raises `OverflowError`.
- `/` produces a floating or complex result. `//` rounds down and rejects
  complex inputs. Floating division and floor division by signed zero
  follow IEEE 754 behavior, producing signed infinities for nonzero
  finite numerators and NaN for zero over zero. Integer floor division
  and complex division by zero raise `ZeroDivisionError`.
- `sqrt`, `exp`, and `log` promote integer inputs to `float64`.
  `float16` arithmetic uses FP32 before rounding back to half precision.

### BFloat16

`"bf16"` and `"bfloat16"` select the same two-byte type. The canonical
name is `"bfloat16"`. BF16 uses eight exponent bits and seven explicit
fraction bits. It has a range close to FP32 and less precision than FP16.
The [Zig implementation](../src/bfloat16.zig) works without special CPU
instructions.

```python
from arvon import Tensor

a = Tensor([1.0, 1.5, -2.0], dtype="bf16")
assert a.nbytes == 6
assert a.bf16_bits().tolist() == [0x3f80, 0x3fc0, 0xc000]
assert (a * 2).tolist() == [2.0, 3.0, -4.0]
assert a.astype("float32").tolist() == a.tolist()
assert (a + a.astype("float16")).dtype == "float32"
```

CPU conversion from FP32 or FP64 rounds directly to the nearest BF16
value, breaking ties to even. Large values can become signed infinity.
Tiny values can become subnormal or signed zero. Numerical conversion
quiets signaling NaNs. To preserve all bits, including NaN payloads,
use [`bf16_bits()`](interop.md#bf16-buffers).

BF16 arithmetic computes in FP32 before rounding. Sum, sum of squares,
and mean accumulate in FP64 on CPU and CUDA, and FP32 in Metal shaders.
On CPU, combining BF16 with 8-bit integers preserves BF16. FP16, FP32,
or 16-bit integers promote it to FP32. FP64 or 32-bit and 64-bit
integers promote it to FP64.

### Complex numbers

`complex64` uses two FP32 components. `complex128` uses two FP64
components. `.real` and `.imag` share storage with the original complex
tensor. For real tensors, `.imag` returns read-only zeros. `conj()`
and `conjugate()` return independent tensors.

```python
from arvon import Tensor

h = Tensor([1.5, 2.0], dtype="float16")
assert h.nbytes == 4
assert (h + 1j).dtype == "complex64"

z = Tensor([1+2j, 3-4j], dtype="complex64")
assert z.real.tolist() == [1.0, 3.0]
assert z.imag.tolist() == [2.0, -4.0]
assert z.conj().tolist() == [1-2j, 3+4j]
assert z.sum_squares().item() == -10-20j
assert (z * z.conj()).real.tolist() == [5.0, 25.0]
```

Complex sums, sums of squares, and means accumulate in `complex128`.
`sum_squares()` sums each number squared without conjugating. For the
sum of squared magnitudes, use `(z * z.conj()).real.sum()`. Complex
minimum and maximum compare the real component first, then the imaginary
component on ties. Casting to a real floating dtype discards the imaginary
component and emits `RuntimeWarning`. Use `.real` to select the real part
explicitly.

## Devices

`Tensor.device` reports the storage location, such as `"cpu"`, `"cuda:0"`,
or `"metal:0"`. Choose a device at construction or move a tensor with
`.to(device)`, `.cpu()`, `.cuda(index)`, or `.metal()`. When device and
dtype are unchanged, `.to()` returns the same object by default. Use
`.to(copy=True)` for a separate allocation.

```python
import arvon as z

a = z.Tensor([[1, 2], [3, 4]], "float32")
plan = z.explain("matmul", a, a, out=a)
assert plan["kernel"] == "cpu.matmul" and plan["staged"]
assert a[0, 0] == 1
if z.cuda_available():
    gpu = a.to("cuda:0")
    result = gpu @ gpu
    assert result.device == "cuda:0"
    assert result.cpu().tolist() == [[7, 10], [15, 22]]
```

All tensor operands and the output must be on one device. Passing
`backend="cuda"` or `backend="metal"` validates that condition. Transfer
through CPU when switching accelerator families. For CUDA, see
[supported operations](cuda.md#operation-support), [nonblocking transfers](cuda.md#pinned-memory),
and [peer copies](cuda.md#peer-copies).

On macOS, `.metal()` selects the system Metal device, `metal:0`.
Floating-point, integer, and complex operations can return Metal tensors
even when the CPU accesses shared Metal memory. Inspect the
[Metal kernel name](op.md#cuda-and-metal-kernels) with `z.explain` to see
where a call runs. Both accelerators support `fill_` and same-dtype
`copy_` for non-floating tensors as well.
