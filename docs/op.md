# Operator registration and dispatch

Arvon defines each built-in operation once in the **primitive registry**.
The **dispatcher** turns that definition and the caller's inputs into an
execution plan. The **kernel registry** selects an implementation for the
device that owns the data. Python functions, tensor methods, and numeric
operators share this path.

For the Python API, start with the [tensor guide](tensors.md). This guide
follows a call from Python through the Zig implementation.

- [Trace a matrix multiplication](#trace-a-matrix-multiplication)
- [Primitive registry](#primitive-registry) and [type promotion](#broadcasting-and-type-promotion)
- [Tensor layout and storage](#tensor-layout-and-storage)
- [Execution plans](#execution-plans) and [output aliasing](#outputs-and-aliasing)
- [Function transforms](#function-transforms), [automatic differentiation](#automatic-differentiation), and [mixed precision](#mixed-precision)
- [Kernel selection](#kernel-selection) on CPU, CUDA, and Metal
- [Custom primitives](#custom-primitives) and [extending the built-ins](#extending-the-built-ins)

## Trace a matrix multiplication

Start with a CPU example. Inference predicts the output, `explain` checks
the layouts and kernel, and `matmul` performs the computation. The last
call overwrites the left input, so the plan needs a temporary output.

```python
import arvon as z

a = z.Tensor([[1., 2.], [3., 4.]], "float32")
b = z.Tensor([[2., 0.], [1., 3.]], "float32")
p = z.primitives["matmul"]
assert p.arity == 2 and p.slot == "matrix_multiply"
assert p.abstract_eval(a, b) == z.AbstractValue((2, 2), "float32")
assert z.eval_shape(lambda x, y: (x @ y).sum(), a, b) == z.AbstractValue((), "float32")

expected = [[4., 6.], [10., 12.]]
assert (a @ b).tolist() == expected
assert (a @ b).sum().item() == 32.
assert z.vmap(lambda row: row @ b)(a).tolist() == expected

plan = z.explain("matmul", a, b, out=a)
assert plan["kernel"] == "cpu.matmul"
assert plan["staged"] and plan["output_temporary_bytes"] == a.nbytes
assert z.matmul(a, b, out=a) is a
assert a.tolist() == expected
```

| Call | What Arvon does |
| --- | --- |
| `p.abstract_eval(a, b)` | Checks the contraction dimension, broadcasts batch dimensions, and infers shape and dtype. |
| `a @ b` | The CPython matrix multiplication slot supplies the built-in ID. The dispatcher selects `cpu.matmul` from the input storage. |
| `z.vmap(lambda row: row @ b)(a)` | The batching rule treats the mapped axis as a batch dimension and shares `b` across rows. |
| `z.explain("matmul", a, b, out=a)` | The plan detects overlap and reports the temporary size without reading the matrix elements. |
| `z.matmul(a, b, out=a)` | The kernel writes to separate storage. On success the dispatcher copies the result back and returns `a`. |

```mermaid
flowchart TD
    A[Module function, tensor method, or numeric slot] --> B[Normalize arguments and mode]
    B --> C{Active transform?}
    C -->|Yes| D[Apply the current rule]
    D -->|Delegate to parent| C
    C -->|No| E{Metadata only?}
    E -->|Yes| F[Infer shape and dtype]
    E -->|No| G[Resolve device and infer types and shape]
    G --> S[Apply kernel policy and convert any weak scalar]
    S --> H[Derive layouts and check the destination]
    H --> I[Probe the selected backend]
    I -->|Explain| J[Return diagnostics]
    I -->|Accepted for execution| K[Allocate any required storage]
    K --> L[Run the kernel and write back if needed]
```

## Primitive registry

The [catalog](../src/dispatch/primitive.zig) defines 18 built-ins.
Python exposes them through the read-only `z.primitives` mapping. Each
entry describes its `name`, `kind`, `promotion`, and backend `coverage`.
For functional operations, `op.bind(*inputs)` evaluates the operation
and `op.abstract_eval(*inputs)` predicts the result. Mutation entries
provide metadata only.

Each row assigns a consecutive `u16` ID, tag, kind, promotion policy,
and optional numeric slot. For example,
`op(15, "matmul", .matmul, .standard, .matrix_multiply)` defines matrix
multiplication. The public name defaults to the tag. Overrides such as
`.named("sum_squares")` keep internal tags independent of the Python API.

| Kind | Public operations | Inputs | Batching rule |
| --- | --- | ---: | --- |
| Binary | `add`, `sub`, `mul`, `div`, `floor_divide` | 2 | Elementwise |
| Unary | `neg`, `abs`, `sqrt`, `exp`, `log` | 1 | Elementwise |
| Reduction | `sum`, `sum_squares`, `mean`, `min`, `max` | 1 | Reduction |
| Matrix multiplication | `matmul` | 2 | Contraction |
| Mutation | `fill` and `copy` through `fill_` and `copy_` | 2 | Forbidden |

Zig generates the exhaustive `Operator` enum with `@Enum`. The
[frontend registry](../src/dispatch/registry.zig) checks public names,
slot uniqueness, and slot arity at compile time. `registry.get(op)`
indexes the table by ID. `registry.lookup(name)` supports reflection.
Normal calls already know their ID.

`Schema` derives arity, supported call modes, effects, aliasing,
autocast eligibility, batching, and in-place slot support.
[`Primitive(op)`](../src/ops/infer.zig) binds these to typed inference.
`Inputs` is an array of `arity` abstract values in operand order.
Only reductions have attributes, an axis mask and `keep`. The result
pairs an abstract value with a `TypePlan`.

The Zig examples assume a build that exposes the `arvon` module as in
[build.zig](../build.zig). This one infers the result of a BF16 autocast
without allocating a tensor or initializing a device.

```zig
const std = @import("std");
const core = @import("arvon");

pub fn main() !void {
    const P = core.dispatch.Primitive(.matmul);
    const inputs = P.Inputs{
        try core.AbstractValue.init(.float32, &.{ 2, 3 }),
        try core.AbstractValue.init(.float32, &.{ 3, 4 }),
    };
    const out = try P.infer(inputs, .{}, .{ .precision = .bfloat16 });
    std.debug.assert(out.result.dtype == .bfloat16);
    std.debug.assert(out.types.compute.dtype == .float32);
    std.debug.assert(out.types.accumulator.?.dtype == .float32);
}
```

### Python entry points

[Module initialization](../python/arvon/__init__.py) reads
`_native._primitives()` and exports the native functions for non-mutating
primitives through `__all__`. For example, `z.sum is z._native.sum`.
`z.add(a, b)`, `a.add(b)`, and `a + b` use the same native operation.

The [bindings](../src/bindings/dispatch.zig) map the schema's slot enum to
`Py_nb_*` constants and generate callbacks with the right signatures.
[Primitive metadata](../src/bindings/primitives.zig) also supplies slot
and arity to [transforms.py](../python/arvon/transforms.py), which installs
unary, binary, and reflected methods on tracers.

Binary slots preserve CPython's operand order, including `2 - x` and
`2 / x`. For unsupported operand types they return `NotImplemented` so
Python can try the reflected operation. Supported types still report
shape and value errors. Successful in-place slots return the original
object. Only binary operations with a numeric slot get an in-place slot.

### Broadcasting and type promotion

[`BroadcastPlan(N)`](../src/core/broadcast.zig) aligns trailing dimensions.
Inference needs sizes alone. When binding layouts, the plan records leading
padding and a 32-bit mask of repeated axes per input. Bit zero denotes the
first axis. Existing zero strides count as repeats. [`MatmulSpec`](../src/ops/matmul.zig)
handles vector promotion and removes the matrix dimensions before
broadcasting the remaining batch dimensions.

CPU iteration and CUDA descriptors share [axis coalescing rules](../src/core/iteration.zig).
They merge adjacent axes only when each operand's address progression
permits it. CPU iteration orders axes by output strides. CUDA descriptors
derive strides from the logical order of compact inputs.

[`DType.promote`](../src/dtype.zig) uses a symmetric table generated at
compile time. [`promotion.resolve`](../src/dispatch/promotion.zig) adds
operator-specific policy and produces the type plan used by inference,
diagnostics, and execution.

| Field | Meaning |
| --- | --- |
| `inputs` | Effective input dtypes after applying the schema's conversion policy |
| `weak` | Index of the Python scalar, or `null`. A binary call accepts at most one weak operand. |
| `compute` | Arithmetic precision, which can include `int128` for checked integer reductions |
| `accumulator` | Accumulation precision for matrix multiplication and reductions, otherwise `null` |
| `result` | Storage dtype used for the mathematical result and `out=` validation |

A Python scalar and a rank-zero tensor both have shape `()`. Only the
Python scalar is weak. Inference uses its original type to select the
effective dtype once. Execution and `explain` then convert the value to
`TypePlan.inputs[weak]` and check its range. A `meta` call stops after
inference, so it never calls the scalar's numeric conversion methods.
Zig callers supplying an already converted scalar can set
`Operand.scalar_dtype` to its original type. The dispatcher verifies
that the physical dtype matches the plan.

```python
import arvon as z

x = z.Tensor([1, 2], "float32")
assert (x + 1.0).dtype == "float32"
assert (x + z.Tensor(1.0, "float64")).dtype == "float64"
assert z.explain("add", x, 1.0)["accumulator"] is None
assert z.explain("sum", x)["accumulator"] == "float64"
```

Ordinary promotion uses `standard`. The `floating` policy makes integer
true division produce floating results. `magnitude` maps a complex
absolute value to a real dtype. Reduction policy distinguishes sums,
means, and extrema. A full reduction gives a scalar tensor on the input
device. `keepdim=True` retains reduced axes with size one. Calling `.item()`
reads a Python scalar and can synchronize the device. Storing a wider
accumulator can round or overflow. For example, summing two `float16`
values of 65504 produces positive infinity in `float16`.

## Tensor layout and storage

A tensor's logical value, physical layout, and allocation have different
lifetimes. `layout.abstractify()` extracts the logical shape and dtype.
Execution pairs a borrowed layout with a host address or device buffer.
This lets two views share one allocation and expose different shapes,
strides, or dtypes.

| Type | Responsibility |
| --- | --- |
| [`Shape`](../src/core/shape.zig) | Stores rank and dimensions, validates sizes and overflow, and distinguishes scalars `()` from empty tensors such as `(0, 3)`. |
| [`AbstractValue`](../src/dispatch/abstract.zig) | Describes `shape`, `dtype`, and `weak_type` for inference. It carries no address, strides, or write permission. |
| [`Layout`](../src/core/layout.zig) | Stores shape, dtype, signed byte strides, and byte offset. `dims()` and `steps()` expose the active dimensions and strides. |
| [`View(backend)`](../src/core/view.zig) | Borrows a `*const Layout`, data, and effective write permission for a kernel call. `CpuView` aliases `View(.cpu)`. |
| [`Storage`](../src/core/storage.zig) | Owns or borrows a resource, controls release, and sets the upper bound on write access. |
| [`Tensor`](../src/tensor.zig) | Holds a layout, storage or a reference to its root object, an inherited write limit, and the current writable flag. |
| [`Tracer`](../python/arvon/tracing.py) | Tracks a transformation frame and its underlying value. A batched tracer exposes the logical shape with the mapped axis hidden. |

```python
import arvon as z

x = z.Tensor([[1, 2, 3], [4, 5, 6]], "float32")
v = x[:, ::-1]
c = v.copy()
assert x.shape == v.shape == c.shape == (2, 3)
assert x.dtype == v.dtype == c.dtype == "float32"
assert v.base is x and c.base is None
assert (v.strides, v.offset) == ((12, -4), 8)
assert (c.strides, c.offset) == ((12, 4), 0)
assert z.batch(lambda row: row.sum())(x).shape == (2,)
```

`x`, `v`, and `c` have the same abstract value. The reversed view `v` shares
storage with `x`, while `c` has a fresh contiguous allocation. Both
`x.view(6)` and `c.view(6)` can share their existing storage. The strides
of `v` prevent `v.view(6)`, but `v.reshape(6)` can copy the data.

### Addressing and lifetime

For a nonempty view, the byte address is
`origin + offset + sum(index[i] * strides[i])`. Apply `offset` exactly once.
A negative-stride imported buffer uses the lowest reachable address as
its origin. Check address arithmetic for overflow and skip dereferencing
empty tensors. A foreign allocation may have gaps, so the logical byte
count alone cannot establish the accessible range.

The root tensor keeps the storage alive. Slicing, transposition, expansion,
and compatible dtype reinterpretation can all share it. Expansion can
map several logical positions to one address. Call `copy()` to obtain
independently writable elements.

[Storage](../src/core/storage.zig) is a tagged union. Dtype belongs to
the layout, which lets `view(dtype)` reinterpret the same bytes, including
BF16 bit patterns.

| Variant | Retained resource | Kernel access |
| --- | --- | --- |
| [`CpuStorage`](../src/core/storage/cpu.zig) | A 64-byte-aligned owned block, pinned host memory, or a foreign origin and release callback | `View(.cpu)` with a host address |
| [`CudaStorage`](../src/core/storage/cuda.zig) | A device allocation or external buffer with a lifetime and release policy | `View(.cuda)` with a CUDA device buffer |
| [`MetalStorage`](../src/core/storage/metal.zig) | A Metal buffer and its device and ownership information | `View(.metal)` with a Metal object and byte offset |

Device views validate the device type, reachable range, and requested
write access. Zig restricts normal host dereferencing to `View(.cpu)`.
The [Python resource adapter](../src/storage.zig) manages buffer and
DLPack release callbacks. Only host tensors export the Python buffer
protocol. [DLPack](../src/dlpack.zig) supports CPU and CUDA, including
[CUDA stream handoff](cuda.md#dlpack-handoff). Metal DLPack is unavailable.

### High-rank metadata in Zig

Ranks zero through four store dimensions and strides inline. At ranks
five through 32, `Shape.init` and `AbstractValue.init` borrow the input
dimensions. Keep those dimensions alive or use `Shape.initCopy` with
independent backing. Provide separate `Layout.Spill` buffers for
simultaneously live high-rank layouts.

```zig
const std = @import("std");
const core = @import("arvon");

pub fn main() !void {
    const values = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const layout = try core.Layout.init(.float32, &.{ 2, 3 }, null);
    const aval = layout.abstractify();
    const host = core.CpuView{
        .layout = &layout,
        .data = std.mem.sliceAsBytes(&values).ptr,
    };
    std.debug.assert(aval.shape.rank == 2 and host.read(f32, 4) == 5);

    var axes: core.Layout.Spill = undefined;
    var reversed_axes: core.Layout.Spill = undefined;
    const x = try core.Layout.init(.float32, &.{ 1, 2, 1, 3, 4 }, &axes);
    const y = x.sliceAxis(4, 3, 4, -1, &reversed_axes);
    std.debug.assert(x.steps()[4] == 4 and y.steps()[4] == -4);
}
```

- Pass `null` for layout backing only when the result fits inline.
  Broadcasting and inserting an axis can increase the rank. Internal
  constructors such as `dense` assume rank and capacity checks have run.
- High-rank inference takes caller-owned `*Shape.Axes` in `Policy.spill`.
  Metadata-only calls can use stack storage. A high-rank execution plan
  allocates its metadata together and frees it in `deinit`.
- The binding copies temporary layout metadata into each high-rank tensor
  or view. A Python `memoryview` keeps its exporter alive and its shape
  and strides stable. Copying a Zig view alone extends neither lifetime.
  CUDA can release host layout metadata after submission. Device memory
  reuse still depends on [stream ordering](cuda.md#storage-lifetime-across-streams).

## Execution plans

The [dispatcher](../src/dispatch/dispatcher.zig) exposes three ways to
inspect or execute a call. All use the same primitive inference rules.

| Entry point | What it checks | Result |
| --- | --- | --- |
| `infer` | Abstract inputs, attributes, call mode, and precision | Output abstract value and type plan |
| `explain` | Placement, layouts, destination, and the backend probe | Independent diagnostic, including a rejection reason when a probe declines the call |
| `plan` | The same preparation and probe as `explain` | An `ExecutionPlan(op)` only after the backend accepts the call |

`z.explain` returns `operator`, `backend`, `shape`, `dtype`, `compute_dtype`,
`accumulator`, `kernel`, `rejected`, `staged`, and `output_temporary_bytes`.
A rejected probe gives a `None` kernel and a list of kernel-name and reason
pairs. Invalid inputs such as mismatched devices can raise before probing.
The temporary byte count covers only staged output. Diagnostics launch
no numerical kernel. Zig's `explain` copies high-rank output dimensions
to caller-supplied axes before releasing its plan.

### Device placement

[`placement.resolve`](../src/dispatch/placement.zig) derives a single
[`DeviceLocation`](../src/core/resource.zig) from storage. Zig derives
`Backend` from the union with `std.meta.Tag(DeviceLocation)`. Kernels
specialize on the tag. Placement checks the full value, so `cuda:0` and
`cuda:1` share a backend but remain distinct devices.
[`Device`](../src/core/device.zig) handles allocation, transfers, and
device scopes. Tensor creation defaults to CPU unless a device is requested.

The `backend` field of Zig's `dispatch.Options` takes a `DispatchKey`.
Use `.auto` to follow storage, `.meta` for inference only, or
`.{ .backend = .cuda }` to require CUDA while preserving the device ordinal.
Python accepts the corresponding strings `"auto"`, `"meta"`, and `"cuda"`.
Use `device=` or `.to()` to specify an ordinal.

| Request | Outcome |
| --- | --- |
| `a @ b` with CPU inputs | CPU result |
| `z.matmul(a, b, backend="cuda")` with CPU inputs | `ValueError` before output allocation |
| `a @ b` on the same CUDA GPU | A result on that GPU |
| `a @ b` on the same Metal device | A Metal result, using MPS or a kernel that accesses the shared buffer |
| Different input devices or an `out` on another device | Device mismatch, including different ordinals of the same backend |

Weak scalars follow the tensor's device. Explicit backends validate
placement. Use `.to(device)` for [transfers](cuda.md#device-placement).
A backend can also check context compatibility and synchronization after
the device matches.

### Running a plan from Zig

An `Operand` borrows the original layout and buffer. `plan` derives any
broadcast or cast layouts and chooses a `Destination`. The plan resolves
`layout(i)` and `destination.layout()` on demand so it can move safely.
Keep the original layouts, storage, and supplied output alive through
submission and writeback.

```zig
const std = @import("std");
const core = @import("arvon");

pub fn main() !void {
    const Operand = core.dispatch.Operand;
    const layout = try core.Layout.init(.float32, &.{2}, null);
    const left = [_]f32{ 1, 2 };
    const right = [_]f32{ 3, 4 };
    var result: [2]f32 = undefined;
    const a = try Operand.host(.{ .layout = &layout, .data = std.mem.sliceAsBytes(&left).ptr });
    const b = try Operand.host(.{ .layout = &layout, .data = std.mem.sliceAsBytes(&right).ptr });
    const out = try Operand.host(.{
        .layout = &layout,
        .data = std.mem.sliceAsBytes(&result).ptr,
        .writable = true,
    });

    const request = core.dispatch.DispatchKey{ .backend = .cpu };
    var call = try core.dispatch.plan(.add, .{ a, b }, .{ .out = out }, .{ .backend = request });
    defer call.deinit();
    try call.run(null);
    std.debug.assert(result[0] == 4 and result[1] == 6);
}
```

The third argument to `plan` and `explain` is an `Output` tagged union.
Pass `.functional` to request a new result, `.inplace` to update the first
input, or `.{ .out = out }` to write to an explicit operand. Only `.out`
carries an operand. The plan selects the physical destination below.
For abstract evaluation, `dispatch.infer` takes a `Mode` in the same
position and requires no output storage.

| Destination | What the plan retains | Argument to `run` |
| --- | --- | --- |
| `allocate` | Layout for a new result | A fresh buffer on the target device |
| `direct` | The supplied writable operand | `null` |
| `temporary` | The final operand and a separate output layout | `null` |

`run` owns any conversion buffers, uploaded scalars, and temporary outputs
for the call. Preparation cleans up on failure. After `plan` succeeds,
call `deinit` exactly once, including when allocation or execution fails.

### Outputs and aliasing

Functional operations normally create fresh storage. Mutations declare
`write_lhs` and `must_alias`. The dispatcher validates the mode, shape,
dtype, write permission, and internal overlap before selecting a destination.

- `out=` requires the exact inferred shape and dtype. In-place operations
  keep the left shape and enforce conversion restrictions. For example,
  an in-place operation cannot discard an imaginary component or write
  floating results into integer storage.
- Effective write permission combines the storage limit, the limit
  inherited when a view was created, and the object's current flag.
  Different storage objects can borrow overlapping parts of one foreign
  buffer. The alias check compares reachable ranges in the same address
  space.
- Elementwise operations can overwrite compatible identical layouts when
  the kernel permits it. Shifted slices, overlapping matrix operands,
  strided outputs, or narrowing conversions can require staging. When CPU
  autocast has already copied both operands, overlap with the original
  inputs can be safe.
- CUDA and Metal matrix multiplication can write directly to an aligned,
  contiguous, matching output disjoint from the effective inputs. Other
  valid outputs use temporary device storage followed by `Device.copy`
  or `castInto`. Metal also stages checked integer results and complex
  division to protect the destination from overflow or division by zero.

Validate fallible conversions before committing changes to user storage.
A device failure after a direct launch can leave partial writes. Propagate
the failure without retrying an operation that may have written data.

## Function transforms

### Shape inference and views

Use `backend="meta"` for one operation. It returns a dictionary with
`shape` and `dtype` without allocating result storage or loading device
libraries. It cannot detect value-dependent errors such as integer division
by zero. `Primitive.abstract_eval` wraps the result in an
[`AbstractValue`](../python/arvon/abstract.py) for the next inference step.
`AbstractValue.from_value` accepts tensors, numbers, abstract values, and
objects exposing `__arvon_aval__`.

To check a batched matrix product without allocating its inputs, start
with two abstract values. Pass the inferred output into another operation
or trace the entire function.

```python
import arvon as z

a = z.AbstractValue((4, 2, 3), "float32")
b = z.AbstractValue((3, 5), "float32")
product = z.primitives["matmul"].abstract_eval(a, b)
assert product == z.AbstractValue((4, 2, 5), "float32")
assert z.eval_shape(lambda x, y: (x @ y).sum(-1), a, b) == z.AbstractValue((4, 2), "float32")
```

`eval_shape(fn, *inputs)` traces a pure tensor function, including nested
lists, tuples, and dictionaries. Python still runs the function body.
Avoid side effects and branching on tensor values.

[View operations](../src/bindings/view.zig) share indexing, reshaping,
flattening, transposition, axis insertion and removal, and broadcast rules
across tensors and transforms. Shape tracing starts with the actual strides
of a tensor or a dense layout for an abstract input. It carries strides
between view operations, so it can reject an incompatible `x.T.view(-1)`.
The final abstract value exposes just the logical type and shape metadata.

### Composites and batching

[`@z.composite`](../python/arvon/composite.py) wraps a tensor function.
`square(x)` expands to `x * x` and `mean_square(x)` reduces that product.
Each primitive applies its own transform rules. A composite needs no new
primitive ID or kernel and performs no fusion. Preserve the distinction
between `sum_squares(x)` and `sum(x * x)` because the intermediate product
can change rounding or overflow behavior.

```python
import arvon as z


@z.composite
def row_error(x, y):
    return z.mean_square(x - y, dim=-1)


a = z.Tensor([[1.0, 2.0], [3.0, 4.0]])
b = z.Tensor([1.0, 1.0])
assert row_error(a, b).tolist() == [0.5, 6.5]
assert row_error.abstract_eval(a, b) == z.AbstractValue((2,), "float64")
assert z.eval_shape(lambda x: x[:, ::-1].flatten(), a).shape == (4,)
```

### Mapping over a batch

Use `batch(fn, in_axes=0, out_axes=0, *, chunk_size=None)` or its alias
`vmap` to apply a function along an axis. Here each row has three values,
the bias is shared across rows, and the result is a dictionary of tensors.

```python
import arvon as z


def apply(item, *, scale):
    value = item["x"] * scale + item["bias"]
    return {"value": value, "total": value.sum()}


data = {
    "x": z.Tensor(range(15), "float32").reshape(5, 3),
    "bias": z.Tensor([1, 2, 3], "float32"),
}
mapped = z.vmap(apply, in_axes=({"x": 0, "bias": None},), chunk_size=2)
assert mapped(data, scale=2)["total"].tolist() == [12, 30, 48, 66, 84]
assert z.eval_shape(mapped, data, scale=2)["value"].shape == (5, 3)
```

[`batch` and `vmap`](../python/arvon/batching.py) move the mapped axis to
the front and hide it from the function body. In this example, `item["x"]`
has shape `(3,)` inside `apply`, even when the underlying chunk has two rows.
Each nested mapping receives a separate [trace frame](../python/arvon/tracing.py)
and delegates to its parent after applying its rule. Exiting the scope,
including through an exception, restores the parent. A tracer cannot be
used outside its frame.

| Rule | Treatment of the hidden axis |
| --- | --- |
| Elementwise | Insert singleton dimensions after the mapped axis to align visible shapes. |
| Reduction | Resolve logical axes with the native parser, then use `AxisMap` to skip protected leading axes. |
| Contraction | Apply `MatmulSpec` vector promotion and retain the mapped axis as a batch dimension. |
| Mutation | Reject mapping of operations that write to their inputs. |

[Tree handling](../python/arvon/tree.py) lets `in_axes` and `out_axes`
describe individual leaves or entire subtrees. Negative axes count from
the end. Only outputs independent of the mapped axis can use
`out_axes=None`. Mapped dimensions must
have equal lengths. Positional inputs marked `in_axes=None` and keyword
arguments are shared at that level.

A positive `chunk_size` bounds the number of samples in intermediate
tensors. The first chunk determines each output leaf's shape, dtype,
and device. Arvon allocates the final result and fills it one chunk at
a time. An unmapped output with `out_axes=None` uses the first chunk's
shared value. Empty batches and abstract evaluation each run one mapping
pass.

### Automatic differentiation

Use `grad(f)` when `f` returns a scalar tensor of shape `()`. Use
`value_and_grad(f)` to get both the loss and its gradient from one call.
Both differentiate the first positional argument by default. An integer
`argnums` selects one argument. A tuple selects several and returns a tuple
of gradients in the requested order. Arguments may contain nested tuples,
lists and dictionaries. Keyword arguments pass through unchanged.

```python
import arvon as z


def loss(w, b):
    return z.mean_square(w + b)


w, b = z.Tensor([1., 3.]), z.Tensor(1.)
value, (dw, db) = z.value_and_grad(loss, argnums=(0, 1))(w, b)
assert value.item() == 10.
assert dw.tolist() == [2., 4.]
assert db.item() == 6.
assert z.vmap(z.grad(z.square))(w).tolist() == [2., 6.]
assert z.grad(z.grad(z.square))(b).item() == 2.
```

For a vector output, choose a direction in input space or a weight for each
output. The following example uses the Jacobian of elementwise squaring at
`w`, a diagonal matrix with entries 2 and 6. Neither direction requires
materializing that matrix.

```python
v = z.Tensor([3., 2.])
y, dy = z.jvp(z.square, (w,), (v,))
assert dy.tolist() == [6., 12.]

_, push = z.linearize(z.square, w)
assert push(v).tolist() == dy.tolist()

_, pull = z.vjp(z.square, w)
(dw,) = pull(z.Tensor([1., 2.]))
assert dw.tolist() == [2., 12.]
```

- `jvp(f, primals, tangents)` evaluates the function and its directional
  derivative together. The two input trees must match, including each
  tensor's shape, dtype and device.
- `linearize(f, *primals)` returns the value and a reusable function computing
  Jacobian-vector products. Pass one tangent per positional argument.
- `vjp(f, *primals)` returns the value and a reusable pullback. Pass one
  cotangent tree matching the entire output. The pullback returns a tuple
  matching the positional inputs, with zeros for unused leaves. Both
  reusable maps save copies of concrete tensor coefficients, so later
  writes to those tensors do not change the derivative.

[Forward differentiation](../python/arvon/autodiff.py) uses the existing
trace stack. Each JVP rule computes values and tangents with ordinary
Arvon operations. Following [Autodidax](https://docs.jax.dev/en/latest/autodidax.html#vjp-and-grad),
linearization supplies symbolic tangents and evaluates the primal values
immediately. The [linear interpreter](../python/arvon/_linear.py) records
only tangent operations. It can replay them in order or traverse them in
reverse, summing contributions at every shared input. `grad` seeds the
scalar output with one. Zig handles storage, type inference and numerical
kernels. Tensors carry no gradient state.

Use pure functions with real floating-point tensor inputs and outputs.
Keep data-dependent Python branches, mutation and `out=` outside the
transformed function. Supported operations include `add`, `sub`, `mul`,
`div`, `neg`, `sqrt`, `exp`, `log`, `sum`, `sum_squares`, `mean`, `matmul`,
broadcasts, basic indexing, shape views, copies and floating-point
`astype`. Scalar indexing keeps a rank-zero tensor while tracing.
`abs`, `min`, `max` and `floor_divide` have no derivative rule and raise
`NotImplementedError`. Dtype reinterpretation is unsupported. The selected
device must support both the forward and derivative operations.
Differentiating through chunked `vmap` can use extra full-size output
buffers to combine chunk derivatives.

### Mixed precision

[`autocast`](../src/dispatch/autocast.zig) applies only to matrix
multiplication of two `float32` inputs on the selected backend. The
default device is `"cpu"`. Select `"cuda"` or `"metal"` explicitly.
`autocast(None)` temporarily disables conversion. Context exit restores
the previous policy even after exceptions.

```python
import arvon as z

x = z.Tensor([[1, 2]], "float32")
with z.autocast("bfloat16"):
    assert (x @ x.T).dtype == "bfloat16"
    assert (x + x).dtype == "float32"
    with z.autocast(None):
        assert (x @ x.T).dtype == "float32"
    assert z.matmul(x, x.T, backend="meta")["dtype"] == "bfloat16"
assert x.dtype == "float32"
```

The type plan records the rounding choice. CPU converts inputs after
kernel selection and releases conversion buffers after the call. CUDA
uses [device-side conversions](cuda.md#matrix-multiplication-precision).
Metal rounds inputs in a shader before passing FP32 values to MPS.
All three accumulate half and BF16 matrix products in FP32.

For explicit `astype` calls, `dispatch.castInto` uses CPU elementwise
conversion, CUDA floating-point conversion, or the Metal conversion
shader for contiguous destinations in `float16`, `bfloat16`, and `float32`
with supported floating inputs. Other Metal casts use shared memory.

## Kernel selection

The [kernel registry](../src/dispatch/kernel_registry.zig) maps each
`(Operator, Backend)` pair to at most one implementation type at compile
time. That mapping drives coverage, diagnostics, and execution. Each
implementation can select its own algorithm at runtime.

Before binding the output layout, the dispatcher asks the selected kernel
for its optional [planning policy](../src/dispatch/kernel_api.zig).
A kernel can specify accumulation precision, require a temporary for
checked writes, or select its dtype. The dispatcher still checks shapes,
write permissions, and overlap. Both `explain` and execution use these
decisions. The optional `directScalar` check runs only at submission,
when CUDA can check whether the required NPP function is available.

```python
import arvon as z

assert len(z.primitives) == 18
assert z.primitives["matmul"].coverage == {
    "cpu": "full",
    "cuda": "partial",
    "metal": "partial",
}
```

All 18 CPU entries declare `full` coverage. CUDA and Metal each declare
`partial` coverage for all 18 entries. A factory returning `null` marks
an entry `missing`. The compiler checks identity, coverage, and the
signatures below. Device availability, library symbols, and support for
the specific inputs still require runtime checks.

1. [`Query(op)`](../src/dispatch/kernel_api.zig) borrows the input and
   output layouts and `Detail(op)`. Binary operations carry one broadcast
   mask per input. Matrix multiplication and reduction use dedicated
   plans. Other operations use `void`.
2. `probe(*const Query(op)) ?RejectReason` returns `null` on acceptance
   or a `dtype` or `layout` rejection. Planning and diagnostics share
   this check. Missing implementations raise `UnsupportedBackend`.
   Probe rejection during execution planning raises `InvalidOperation`.
3. `run(*const Prepared(op, backend)) KernelError!void` receives the
   typed input and output views and the operation details. `execute`
   invokes the CPU implementation. `executeResident` checks device
   buffers and builds CUDA or Metal views. CUDA can also pass supported
   weak scalar arguments by value.

CUDA and Metal use the same [transfer kernel](../src/kernels/transfer.zig)
for `fill` and `copy`. The broadcasted source layout describes repeated
elements, and the destination device handles the transfer.

The dispatcher propagates placement, library, and execution failures.
It never silently transfers the result to another backend.

### CPU kernels

The [CPU factory](../src/kernels/cpu/registry.zig) specializes by primitive
kind. [`TensorIterator(N)`](../src/core/iterator.zig) uses column zero for
the writable destination and the rest for broadcast inputs. Fill, unary,
and binary loops have one, two, and three columns respectively. Contiguous
views collapse to a single span. Other layouts use output-stride ordering,
negative-stride normalization, and axis coalescing.

- [Elementwise loops](../src/kernels/cpu/elementwise.zig) split flat index
  ranges across workers. Each span can have a [SIMD prefix](../src/kernels/cpu/vectorized.zig)
  and scalar tail. Zero strides replicate scalars. Fallible
  [binary kernels](../src/kernels/cpu/binary.zig) can validate all inputs
  before workers start writing. Integer unary operations stage existing outputs.
- [Conversion, copy, and fill](../src/kernels/cpu/mutation.zig) share this
  traversal. Contiguous copies and fills use bulk operations. Narrowing
  writeback checks integer ranges before committing.
- [Reductions](../src/kernels/cpu/reduction.zig) traverse slices from the
  reduction plan. Floating reductions accumulate in `float64`.
- [Matrix multiplication](../src/kernels/cpu/matmul.zig) handles empty
  output and zero contraction length first. It can call
  [optional CPU BLAS](performance.md#optional-cpu-blas) for compatible
  inputs. Otherwise it uses [Zig GEMM](../src/kernels/cpu/gemm.zig)
  or a generic product.
  [Scheduling](../src/kernels/cpu/schedule.zig), [cache blocking](../src/kernels/cpu/cache.zig),
  and [tuning](../src/kernels/cpu/tune.zig) belong to the kernel.
  Scratch capacity can be reused, with fresh input data for each call.
  Set `ARVON_GEMM_AUTOTUNE=0` to disable empirical tuning.

### CUDA and Metal kernels

The [CUDA factory](../src/kernels/cuda/registry.zig) registers transfers,
`cuda.cublas.resident` for matrix multiplication, and library-backed tensor
operations. See [operation support](cuda.md#operation-support),
[broadcasting](cuda.md#broadcasting-and-scalar-operands), and
[stream ordering](cuda.md#streams-and-events) for dtype limits, library
selection, and asynchronous completion.

The [Metal factory](../src/kernels/metal/registry.zig) selects a path from
the input and output layouts. `explain` reports that choice. Results
remain in Metal storage on all paths.

| Kernel | Execution |
| --- | --- |
| [`metal.mps`](../src/kernels/metal/matmul.zig) | MPS matrix multiplication uses FP32 arithmetic. Device conversions handle half and BF16 inputs and outputs. |
| [`metal.compute.*`](../src/kernels/metal/tensor.zig) | [Shaders](../csrc/metal/tensor.metal) read strided inputs for half, BF16, and FP32 elementwise operations and multi-axis reductions. These reductions use FP32 accumulators. Same-dtype integers support add, subtract, multiply, floor divide, negation, and absolute value in shaders. The `complex64` shader handles add, subtract, multiply, divide, and negation. |
| [`metal.shared.cpu.*`](../src/kernels/metal/shared.zig) | CPU kernels access the shared `MTLBuffer` directly for cases including `float64`, `complex128`, integer and complex reductions, and integer and complex matrix multiplication. FP64 reductions retain FP64 precision. |
| `metal.runtime.*` | Fill and same-dtype copy use `Device.copy`. |

## Custom primitives

Use a [custom primitive](../python/arvon/custom.py) for a named operation
with its own inference, kernels, or batching rule. For a composition of
existing operations, [`@z.composite`](#composites-and-batching) already
provides inference and batching through those operations.

```python
import arvon as z


@z.custom_op("demo::double")
def double(x):
    return x + x


@double.register_meta
def infer_double(x):
    return x


@double.register_batch
def batch_double(xs, axes):
    return double(xs[0]), axes[0]


@double.register_jvp
def double_jvp(xs, ts):
    return double(xs[0]), ts[0] + ts[0]


try:
    x = z.Tensor([1., 2.], "float32")
    assert z.grad(lambda v: double(v).sum())(x).tolist() == [2., 2.]
    assert double(x).tolist() == [2., 4.]
    assert z.eval_shape(double, x) == z.AbstractValue((2,), "float32")
    assert z.vmap(double)(x).tolist() == [2., 4.]
finally:
    z.unregister(double)
```

The dynamic registry belongs to the Python interpreter. Built-ins bypass
it. Each custom operation has a unique `namespace::name` and accepts a
fixed number of positional tensor inputs. Pass attributes by keyword.

1. **Declare the operation.** `custom_op` infers arity and registers the
   decorated function as a CPU kernel. Attach a meta rule before calling
   it. Alternatively, use `register_primitive(name, CustomSchema(arity), infer)`.
   The inference callback returns a strong `AbstractValue` or a dictionary
   containing `shape` and `dtype`.
2. **Register implementations.** Use
   `register_kernel(op, backend, fn, name=..., priority=..., supports=...)`.
   Within each backend, names and integer priorities must be unique.
   Arvon checks optional `supports` predicates against abstract inputs in
   descending priority order, then runs the first match. Exceptions from
   that implementation propagate directly to the caller.
3. **Return fresh storage.** The result must match the inferred shape,
   dtype, and input device. The [native validation](../src/bindings/custom.zig)
   requires owned storage disjoint from every input. A view of a fresh
   result is valid.
4. **Define batching when needed.** Use `@op.register_batch` or
   `register_rule(op, "batch", fn)`. The callback receives
   `(xs, axes, **params)` and returns the result and its mapped axis.
   Mapping without a rule raises an error.
5. **Define derivatives when needed.** Use `@op.register_jvp` or
   `register_rule(op, "jvp", fn)`. The rule receives
   `(primals, tangents, **params)` and returns `(value, tangent)`.
   Both results must match the inferred shape and dtype. Express the
   tangent as a linear function of the input tangents using supported
   primitives so that reverse mode can transpose it.
6. **Unregister when finished.** `unregister(op)` removes the name and
   invalidates future calls through the old object. In-flight calls
   retain their callback snapshots.

## Extending the built-ins

### Source boundaries

The primitive registry depends on shared types and inference. Each
backend depends on the common kernel API and primitive declarations.
The kernel registry gathers those implementations, and the dispatcher
uses both registries. Keep backend imports out of primitive definitions
and imports of the kernel registry out of backend implementations.

See the [source layout](development.md#source-layout) for the modules
that own each part of a call.

Binding modules receive tensor operations through `Api(comptime T: type)`
where needed. Keep [`src/python.zig`](../src/python.zig) reusable across
CPython extensions. It imports only `py` and `std`. Keep buffer and dtype
adaptation in [buffer.zig](../src/buffer.zig), scalar conversion in
[scalar.zig](../src/scalar.zig), DLPack handling in [dlpack.zig](../src/dlpack.zig),
and Python resource ownership in [storage.zig](../src/storage.zig).

### Adding an operator or backend

1. Append a schema with the next stable ID. Preserve existing IDs and
   declare the public name, kind, promotion rule, and any numeric slot.
   Check inference, batching, effects, and aliasing for the new operation.
2. Implement the CPU kernel and review each accelerator factory. For an
   unsupported pair, return `null` explicitly. Check default switch branches
   so a new operation cannot inherit an unrelated implementation.
3. For a new backend, add a `DeviceLocation` tag and implement its device
   and kernel operations. The tag supplies the coverage column, the
   Python backend name, and the explicit dispatch option. Verify the
   claimed coverage with shared tests.
4. Limit compile-time expansion to bounded combinations of operators and
   backends. Keep dtype specialization inside kernels. Resolve sizes,
   strides, aliases, thread counts, and device availability at runtime.
   Cross-call caches must release borrowed views, input addresses, and
   Python references when the call ends.

### Regression checks

Run `zig build test` for Zig and Python coverage. Inspect the individual
skip reasons with `PYTHONPATH=python .venv/bin/python -m unittest discover -s tests -v`.
Record device-dependent skips separately from passes.

| Area | Tests and checks |
| --- | --- |
| Registration | [Registry tests](../tests/test_registry.py) cover native identity, custom registration conflicts, callbacks in flight, and storage validation. |
| Dispatch | [Dispatch](../tests/test_dispatch.py) and [modes](../tests/test_modes.py) cover weak scalars, zero-dimensional tensors, negative strides, broadcasting, aliasing, metadata, and autocast recovery. |
| Views and writes | [Elementwise tests](../tests/test_elementwise.py) and [view transforms](../tests/test_view_transforms.py) cover strided construction, copy and fill, narrowing failures, and nested views. |
| Differentiation | [Autodiff tests](../tests/test_autodiff.py) check directional finite differences, adjoints, nested gradients, custom JVPs, and reusable maps. |
| Transforms | [Batching](../tests/test_transforms.py), [composition](../tests/test_transform_composition.py), and [trees](../tests/test_batch_trees.py) check logical axes, nested scopes, output structures, and chunking. |
| Device kernels | [Device tests](../tests/test_devices.py) and [CUDA tests](../tests/test_cuda.py) check placement, transfers, and CPU agreement. Include `[M, 0] @ [0, N]`, overlapping `out=`, and mixed FP32 and FP64 products where supported. |

For performance changes, run the [dispatch and matrix benchmarks](performance.md).
Separate first-call tuning from steady-state runs and track ReleaseFast
build time and extension size.

### Design references

- JAX's [primitive binding](https://github.com/jax-ml/jax/blob/907b63dcc5171b2d2c88ea857a337794878d137a/jax/_src/core.py#L641-L740),
  [ShapedArray](https://github.com/jax-ml/jax/blob/907b63dcc5171b2d2c88ea857a337794878d137a/jax/_src/core.py#L2434-L2450),
  and [BatchTracer](https://github.com/jax-ml/jax/blob/907b63dcc5171b2d2c88ea857a337794878d137a/jax/_src/interpreters/batching.py#L131-L164)
  informed the shared entry point for eager calls and transforms.
- PyTorch's [operator declarations](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/aten/src/ATen/native/native_functions.yaml#L3786-L3797),
  [kernel selection](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L342-L400),
  and [TensorImpl](https://github.com/pytorch/pytorch/blob/baee9fdf968b24ba0c29f1c3cdd4741af43af78e/c10/core/TensorImpl.h#L3016-L3053)
  illustrate separate responsibilities for schemas, dispatch, storage, and strides.
- Candle's [Storage](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/storage.rs#L12-L16)
  and [DeviceLocation](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/device.rs#L4-L20)
  informed the device resource model. Arvon keeps dtype in the layout and
  registers numerical operations in the kernel registry.
