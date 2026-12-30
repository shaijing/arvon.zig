# CUDA in Arvon

Arvon runs tensor operations on the device that owns the data. Move a tensor
with `.cuda()` or `.to("cuda:0")`, keep intermediate results on the GPU, and
use `.cpu()` or `.item()` when the host needs a result.

- [Installation and device selection](#installation-and-device-selection)
- [Tensor operations](#tensor-operations) and [matrix multiplication precision](#matrix-multiplication-precision)
- [Streams and events](#streams-and-events), [graph capture](#graph-capture), and [profiling](#timing-and-profiling)
- [Memory and transfers](#memory-and-transfers), including [pinned memory](#pinned-memory) and [peer copies](#peer-copies)
- [Library discovery](#library-discovery) and [loading policies](#loading-policies)
- [Zig runtime](#zig-runtime), including [NVRTC](#compiling-cuda-code) and [kernel launches](#launching-a-kernel)

## Installation and device selection

On Linux x86_64 and aarch64, install **one** CUDA extra. Choose the same
major version as other frameworks in the environment. The system supplies
the NVIDIA driver, which must support the selected runtime. Building Arvon
itself requires neither the CUDA SDK nor `nvcc`.

| User-space libraries | Development environment | Install from source |
| --- | --- | --- |
| CUDA 12.x, starting at 12.6 | `uv sync --extra cuda12` | `python -m pip install '.[cuda12]'` |
| CUDA 13.x | `uv sync --extra cuda13` | `python -m pip install '.[cuda13]'` |

Add `--extra numpy` to `uv sync` for NumPy interoperability. Both CUDA extras
include cuBLAS, cuDNN, cuTENSOR, NPP, and the other [bound libraries](#library-discovery).
Use `.venv/bin/python` for the examples in a development checkout.

Importing Arvon leaves CUDA uninitialized. To pin a major version or use
a custom library directory, [configure the loader](#loading-policies)
before the first availability check or CUDA tensor allocation.

```python
import arvon as z

print("Visible devices:", z.cuda.device_count())
if z.cuda.is_available():
    with z.cuda.device(0):
        info = z.cuda.get_device_properties()
        print(info.name, info.total_memory, info.multi_processor_count)
        print(z.cuda.get_device_capability())  # (major, minor)
        free, total = z.cuda.mem_get_info()
        print(f"{free / total:.1%} free")
```

`device_count()` returns the number of devices visible to the runtime, or
zero if the runtime is unavailable. `z.cuda.is_available()` and
`z.cuda_available()` also check that Arvon can use cuBLAS on the current
device. Individual operations may need additional libraries.

The [Python control API](../python/arvon/cuda.py) accepts zero-based device
indices and strings such as `"cuda:0"`. Omitting the device or passing
`"cuda"` selects the calling thread's current device. Use
`z.cuda.current_device()` to read it, `z.cuda.set_device(index)` to change it,
or `with z.cuda.device(index)` to restore the previous selection on exit.
`z.cuda.get_device_name()` returns the name alone.

## Tensor operations

### Device placement

All tensor operands and `out=` must reside on the same GPU. Python numbers
follow the tensor's device. An explicit `backend="cuda"` checks placement.
Passing CPU tensors to that backend raises `ValueError` in both execution
and `explain`, before output allocation. Move inputs explicitly.

```python
import arvon as z

x = z.Tensor([[1, 2], [3, 4]], "float32").to("cuda:0")
y = (x @ x.T) + 1
assert y.device == x.device == "cuda:0"
total = y.sum()
assert total.shape == () and total.device == y.device
assert total.item() == 56
assert y.sum(dim=1).cpu().tolist() == [18, 38]
```

Use `z.explain("matmul", x, x, out=x)` to inspect the plan without
launching a kernel. `staged=True` means that Arvon computes into a temporary
on the same device before writing back. `output_temporary_bytes` counts only
that output. Input packing, conversions, and library workspaces are separate.
The reported kernel identifies the [registered implementation](op.md#kernel-selection).
Its choice of NVIDIA library can still depend on strides and scalar arguments.

### Operation support

The table lists the main paths for floating-point tensors. Missing libraries
and unsupported dtype combinations raise errors. CUDA execution never
moves the computation to the CPU implicitly.

| Operation | Implementation |
| --- | --- |
| `matmul` | cuBLASLt or cuBLAS, with device-side conversion for mixed floating inputs |
| `add`, `sub`, `mul` | cuDNN, cuTENSOR, or NPP according to the broadcast pattern and scalar operands |
| `sum`, `sum_squares`, `mean`, `min`, `max` | cuDNN reductions |
| `neg`, `sqrt`, `exp`, `log` | cuTENSOR |
| `abs` | NPP |
| `div`, `floor_divide` | NPP division, plus cuTENSOR for flooring |
| `fill_`, `copy_` | CUDA runtime, including same-dtype copies and broadcasting |

**Floating point.** Arvon supports `float16`, `bfloat16`, `float32`, and
`float64`. Elementwise kernels widen half and BF16 inputs to `float32`.
Reductions group the retained and reduced axes, support multiple axes and
`keepdim`, and accumulate in `float64`. The result uses the inferred storage
dtype. A full reduction returns a scalar tensor on the GPU. Floating
division and floor division by signed zero produce signed infinities or NaN
without a host-side divisor check. Elementwise and reduction inputs have a
limit of `2^31 - 1` logical elements.

`x.astype(dtype)` creates independent storage on the same device. A
same-dtype copy needs no cuDNN. Conversions between the four floating types
use cuDNN, with an [NVRTC compatibility kernel](../src/kernels/cuda/bf16.zig)
for BF16 conversions on pre-Ampere devices.

**Integer and complex arithmetic.** These paths require matching input
dtypes and have narrower [support limits](../src/kernels/cuda/numeric.zig).

- `int8`, `uint8`, `int16`, and `int32` support addition, subtraction,
  multiplication, negation, absolute value, minimum, maximum, sum, mean,
  and bounded sums of squares. The worst-case integer partial sum must fit
  exactly in `float64` for sum, mean, and sum of squares. This rules out
  nonempty `int32` sums of squares. Range checks can synchronize before
  writeback.
- `complex64` and `complex128` support addition, subtraction, multiplication,
  negation, sum, mean, and sum of squares. The latter squares each complex
  value without conjugation. The input limit is `(2^31 - 1) // 2` elements
  because the kernels also address real and imaginary components separately.

### Broadcasting and scalar operands

The [CUDA tensor kernels](../src/kernels/cuda/tensor.zig) use the broadcast
masks from the [shared plan](op.md#broadcasting-and-type-promotion).

- For one-sided broadcasts, cuDNN can reuse the second operand. Arvon
  coalesces adjacent axes into a four-dimensional descriptor and can swap
  operands while preserving the sign of subtraction. Only distinct values
  need packing. Two-sided broadcasts and complex high-rank layouts can use
  cuTENSOR mode labels. Layouts outside the library's limits expand on the GPU.
- For supported floating-point addition, subtraction, multiplication, and
  division or floor division by a scalar, NPP accepts a Python number by
  value. Supported integer addition, subtraction, and multiplication can
  use the same optimization. This avoids allocating and uploading a scalar.
- NPP division and complex binary operations reuse repeated leading blocks.
  Large repetitions split into whole periods with a target size of 1 MiB.
  Inner zero strides can still require expansion. Integer binary operations
  select the broadcast layout before widening the inputs.

### Matrix multiplication precision

`autocast` affects a pair of `float32` matrix operands on the selected
backend. It rounds inputs to `float16` or `bfloat16`, accumulates in
`float32`, and stores the result in the requested low-precision dtype.
The separate FP32 precision setting is local to the calling thread and
keeps the result dtype at `float32`.

```python
import arvon as z

x = z.Tensor([[1, 2], [3, 4]], "float32", device="cuda")
with z.autocast("bfloat16", device="cuda"):
    y = x @ x
assert y.dtype == "bfloat16" and x.dtype == "float32"

saved = z.get_float32_matmul_precision()
try:
    z.set_float32_matmul_precision("high")
    assert (x @ x).dtype == "float32"
finally:
    z.set_float32_matmul_precision(saved)
```

`"highest"` uses standard FP32, `"high"` permits TF32, and `"medium"` permits
fast BF16 or TF32 computation. The selected algorithm depends on the
hardware and libraries. Both reduced input precision and changes in reduction
order can affect rounding.

### Matrix layouts and batching

[Matrix multiplication](../src/kernels/cuda/matmul.zig) passes aligned
row-major, transposed, and pitched matrices directly to the library when
their dtype already matches. Arvon packs incompatible layouts, such as a
negative stride within a matrix, on the device.

Consecutive left matrices sharing a right operand can fold into the row
dimension. Regular offsets allow strided batched GEMM. For 8 to 4096
irregular batches, Arvon can submit arrays of device pointers to cuBLAS.
During graph capture it issues individual calls for those irregular batches.

For a single matrix product or an eligible batch with a shared input,
[cuBLASLt](../src/kernels/cuda/cublaslt.zig) requires all three pointers to
be 256-byte aligned. Arvon checks up to eight candidates in estimated-time
order and selects the first valid algorithm within an 8 MiB + 128 KiB
workspace budget. This can allow split-K parallelism for a long contraction
dimension.

The cache key includes dimensions, transposes, leading dimensions, dtype,
compute mode, batch count, and batch strides. Each submission reserves only
the chosen workspace size and releases it in stream order. Warm-up also
looks for a zero-workspace algorithm for capture or memory pressure.
If no suitable cuBLASLt algorithm is available, Arvon can choose cuBLAS
before launch. A failed launch propagates the error.

## Streams and events

Operations on Arvon-owned CUDA tensors usually return as soon as the work
is queued. An `ExecutionContext` selects the device and stream for each
submission. cuBLAS, cuBLASLt, cuDNN, cuTENSOR, and NPP use that stream.
Reads, some transfers, external buffers, and integer range checks may wait
for completion. Asynchronous failures can surface at a later call or
synchronization point.

`z.cuda.Stream(device=None, priority=0, non_blocking=True)` creates an
ordered work queue. Each thread has a current stream per device, initially
`z.cuda.default_stream()`. Use `z.cuda.current_stream()` to inspect it.
`z.cuda.set_stream(s)` keeps the stream alive until the selection changes.
`with z.cuda.stream(s)` selects both the stream and its device, then
restores both on exit.

```python
import arvon as z

producer = z.cuda.Stream()
consumer = z.cuda.Stream()
with z.cuda.stream(producer):
    x = z.Tensor([[1, 2], [3, 4]], "float32").cuda()
    y = x @ x
    ready = producer.record_event()

with z.cuda.stream(consumer):
    consumer.wait_event(ready)
    result = y @ x
    finished = consumer.record_event()

finished.synchronize()
assert result.cpu().tolist() == [[37, 54], [81, 118]]
```

| Goal | Call | Effect |
| --- | --- | --- |
| Mark completed work | `e = s.record_event()` or `e.record(s)` | Records a point in the stream. An existing event can be recorded again. |
| Order GPU work | `s.wait_event(e)` or `e.wait(s)` | Subsequent work on `s` waits for that point. The host can keep submitting work. |
| Join two streams | `s.wait_stream(other)` | Waits for work already submitted to `other`. |
| Poll completion | `s.query()` or `e.query()` | Reports whether the stream or event has completed. |
| Wait on the host | `s.synchronize()` or `e.synchronize()` | Blocks until the stream or event completes. |
| Wait for the device | `z.cuda.synchronize()` or `z.cuda_synchronize()` | Waits for the current device. Pass an explicit device index to select another GPU. |

Stream and event operations require compatible CUDA contexts. Independent
streams can overlap work when the hardware and dependencies permit it.

### Storage lifetime across streams

Arvon tracks one completion event per owned allocation, shared by its views.
Before submission, the stream waits for the last use of each allocation.
After submission, Arvon records completion for both inputs and outputs.
This also protects a block reused on another stream after its last Python
reference disappears. Transfers use a synchronous path when event tracking
is unavailable.

The explicit event in the previous example illustrates the ordering API.
Arvon establishes the dependency automatically for its own tensors.

```python
import arvon as z

producer = z.cuda.Stream()
consumer = z.cuda.Stream()
with z.cuda.stream(producer):
    x = z.Tensor([1, 2, 3], "float32").cuda()
with z.cuda.stream(consumer):
    y = x.copy()
del x
assert y.tolist() == [1, 2, 3]
```

When passing `s.cuda_stream` to another library, keep the Python stream
alive. The integer is a borrowed pointer, with `0` identifying the default
stream. Before external access, make the consumer wait for the producer.
After queuing external work, call `tensor.record_stream(s)` before releasing
the tensor. This tells Arvon when it can use the storage again. It cannot
repair a race that already occurred.

### DLPack handoff

A consumer queries `__dlpack_device__()` and passes its stream to the
producer. Arvon orders different streams with events. The [DLPack
adapter](../src/dlpack.zig) uses these CUDA stream identifiers for export.

| `stream` | Meaning |
| --- | --- |
| `1` | Legacy default stream |
| `2` | Per-thread default stream |
| `-1` | The caller handles ordering |
| `0` | Invalid for DLPack, even though `Stream.cuda_stream` uses zero for the default stream |

For other streams, pass the native stream pointer. Direct capsule imports
and producers without stream support require device synchronization.
Arvon also synchronizes the device when an export is finally released
because an external consumer may have used additional streams.

## Graph capture

A CUDA graph replays operations at fixed storage addresses. Warm up on a
non-default stream with preallocated inputs and `out=`. To change the next
input, update the existing tensor with `copy_` outside capture. Rebinding
the Python variable leaves the captured address unchanged.

```python
import arvon as z

x = z.Tensor([[1, 2], [3, 4]], "float32").cuda()
weight = x.copy()
out = x.copy()
s = z.cuda.Stream()
g = z.cuda.CUDAGraph()

with z.cuda.stream(s):
    z.matmul(x, weight, out=out)
with z.cuda.graph(g, stream=s):
    z.matmul(x, weight, out=out)

x.copy_(z.Tensor([[2, 0], [0, 2]], "float32").cuda())
g.replay()
assert out.cpu().tolist() == [[2, 4], [6, 8]]
g.reset()
```

- **Capture** records submissions. Use Arvon-owned CUDA storage on one
  device. External DLPack storage, new outputs, alias temporaries, extra
  workspace allocations, transfers, `copy_`, and host synchronization
  are incompatible with capture. Start with contiguous matrices of the
  same dtype and direct output. Keep the device and stream fixed.
- **Replay** submits the graph to the current stream of the capture device.
  It rebuilds storage dependencies and updates the original outputs.
  The graph retains its tensors until `reset()`, successful recapture,
  or destruction.
- **Cleanup** happens automatically if the `z.cuda.graph(g)` block raises.
  The context manager aborts capture and restores the previous selection.
  Omitting `stream=` creates a non-default stream. Pair manual
  `g.capture_begin()` and `g.capture_end()` on the same thread and
  non-default stream. Check state with `z.cuda.is_current_stream_capturing()`.

During capture, explicit `record_stream`, allocator changes, and cache
clearing are disabled. Arvon defers reclaiming other CUDA or pinned tensors
dropped during capture until capture ends or aborts.

## Timing and profiling

For GPU time, enable timing on both events, record them on the same stream,
and wait for the end event. `elapsed_time` returns milliseconds for the
whole interval. This example warms up once before recording 20 products.

```python
import arvon as z

x = z.Tensor(range(256), "float32").reshape(16, 16).cuda()
out = x @ x
start = z.cuda.Event(enable_timing=True)
end = z.cuda.Event(enable_timing=True)
with z.cuda.profiler.profile():
    with z.cuda.nvtx.range("matmul loop"):
        start.record()
        for _ in range(20):
            z.matmul(x, x, out=out)
        end.record()
    end.synchronize()
    z.cuda.nvtx.mark("complete")
print(start.elapsed_time(end), "ms")
```

`z.cuda.profiler.start()` and `stop()` delimit collection for an external
CUDA profiler. The profiler generates the report. Pair `nvtx.range_push`
and `nvtx.range_pop` on the same thread, or use `z.cuda.nvtx.range`.
NVTX calls become no-ops if the build cannot find NVTX 3 headers. Range
calls may return negative values when no collector is attached.

For end-to-end latency, synchronize before starting the host clock and
after the final submission. This measures elapsed seconds per call,
including Python and launch overhead.

```python
import time
import arvon as z

a = z.Tensor(range(256), "float32").reshape(16, 16).cuda()
out = a @ a.T  # Warm up before measuring.
z.cuda_synchronize()
start = time.perf_counter()
for _ in range(100):
    z.matmul(a, a.T, out=out)
z.cuda_synchronize()
print((time.perf_counter() - start) / 100, "s per call")
print(z.cuda_memory_stats())
```

For a comparison with PyTorch using the same inputs and stream, see
the [CUDA matrix multiplication benchmark](performance.md#cuda-benchmark).

## Memory and transfers

### Allocator backends

The default [native allocator](../src/runtime/cuda/memory.zig) matches free
blocks by GPU, primary context, and capacity class. It rounds requests up
to multiples of 64 bytes through 256 bytes, then divides each power-of-two
interval into four classes. Blocks above 128 MiB use the exact requested
size and bypass the free list. Across all devices, the cache holds up to
128 blocks totaling at most 128 MiB. On allocation failure due to memory
pressure, Arvon clears idle blocks and retries once.

The two requests below can reuse a 320-byte block. The tensor's accessible
range still follows its logical layout, and a live view keeps its block in use.

```python
import arvon as z

z.cuda.configure_allocator("native")
z.cuda.empty_cache()
x = z.Tensor(range(65), "float32").cuda()
assert x.nbytes == 260
del x
y = z.Tensor(range(79), "float32").cuda()
assert y.nbytes == 316
print(z.cuda.memory_stats())
```

Devices and runtimes with CUDA memory pool support can use `cudaMallocAsync`.
This backend orders allocation and release on the stream and bypasses
Arvon's free list. Switching backends affects the whole process and clears
the old cache. Live blocks keep their original release policy. Selecting an
unavailable backend raises an error.

```python
import arvon as z

previous = z.cuda.memory_stats()["backend"]
try:
    z.cuda.configure_allocator("cudaMallocAsync")
    x = z.Tensor([1, 2, 3], "float32").cuda()
    assert x.cpu().tolist() == [1, 2, 3]
finally:
    z.cuda.configure_allocator(previous)
```

### Memory statistics

`z.cuda.mem_get_info()` gives free and total device memory in bytes for
one GPU. `z.cuda.memory_stats()` and `z.cuda_memory_stats()` aggregate
Arvon-owned tensors and temporary workspaces across all GPUs in the
process. They exclude imported memory, pinned host buffers, vendor
libraries' internal allocations, and raw allocations from Zig's
`Scope.allocate`.

| Field | Meaning |
| --- | --- |
| `backend` | Allocator for new requests |
| `allocated_bytes` | Requested bytes in live blocks, counting one byte for an empty allocation |
| `reserved_bytes` | Capacity of live and cached blocks, including size-class rounding |
| `peak_allocated_bytes`, `peak_reserved_bytes` | High-water marks since the last reset |
| `cached_bytes`, `cached_blocks`, `cache_limit_bytes` | Idle capacity, number of idle blocks, and byte limit |
| `cache_hits`, `cache_misses` | Cumulative reuses and successful new allocations |
| `async_allocations` | Successful `cudaMallocAsync` calls |

`z.cuda.memory_allocated()` and `memory_reserved()` read the current byte
counts. `max_memory_allocated()` and `max_memory_reserved()` read the peaks.
`reset_peak_memory_stats()` resets the peaks to the current values.

`z.cuda.empty_cache()` and `z.empty_cache()` release idle Arvon blocks,
idle CPU caches, and [library handles](#library-handles-and-caches).
Live tensors and views stay valid. CUDA's own memory pool may retain
physical memory.

### Pinned memory

`tensor.pin_memory()` copies a CPU tensor to page-locked memory. It returns
the same object for an already pinned tensor and raises for a CUDA tensor.
Views share the pinned state. Reuse these buffers where possible because
the operating system cannot page them out.

```python
import arvon as z

data = z.Tensor(range(128), "float32").reshape(16, 8).pin_memory()
assert data.is_pinned()
gpu = data.to("cuda", non_blocking=True)
gpu.copy_(data, non_blocking=True)
result = gpu.cpu(non_blocking=True)
assert result.is_pinned()
assert result.tolist() == data.tolist()
```

`.to(device=None, *, copy=False, dtype=None, non_blocking=False)` returns
the original object when both device and dtype match, unless `copy=True`.
`non_blocking=True` permits asynchronous transfer when the storage and
requested conversion allow it.

| Direction | Behavior with `non_blocking=True` |
| --- | --- |
| Pinned CPU to CUDA | The call can return before the copy finishes. Keep the source unchanged, including through exported buffers or external pointers. Pageable inputs transfer synchronously. |
| CUDA to a new CPU tensor | `.cpu()` or `.to("cpu")` creates a pinned result. Its first CPU access, buffer export, or release waits for completion. A subsequent upload can use stream events. |
| CUDA to an existing CPU tensor | `copy_` waits for the download. An existing `memoryview` could otherwise read incomplete data. |

### Peer copies

`z.cuda.can_device_access_peer(destination, source)` checks the required
direction. Arvon submits `cudaMemcpyPeerAsync` and handles noncontiguous
layouts on the corresponding devices. With event tracking on both sides,
the destination stream waits for the source, and the source stream waits
for completion before reusing the buffer. Unsupported peer access raises an
error. The example chooses a host transfer explicitly in that case.

```python
import arvon as z

if z.cuda.device_count() >= 2:
    src = z.Tensor([1, 2, 3], "float32").cuda(0)
    if z.cuda.can_device_access_peer(1, 0):
        dst = src.to("cuda:1", non_blocking=True)
    else:
        dst = src.cpu().cuda(1)
    assert dst.device == "cuda:1"
    assert dst.tolist() == src.tolist()
```

Only explicit transfers and compatible `copy_` calls cross device boundaries.
Arithmetic still requires all operands on the same GPU.

## Library discovery

The [loader](../src/runtime/cuda/loader.zig) opens libraries on demand.
Use `cuda_libraries(*names)` to inspect specific components and their
dependencies, or omit the names to check all 17 components. This probe
checks the installation. Use `cuda_available()` separately to check the
device and matrix multiplication path.

```python
import arvon as z

for name, info in z.cuda_libraries("runtime", "cublas", "cudnn", "cutensor", "npps").items():
    print(name, info["soname"], info["source"], info["bindings"], info["error"])
```

`available` means the library opened. `bindings` means the required symbols
are present. `source` is `system`, `resident`, `directory`, or `None`.
Check `error` for missing files, dependencies, conflicting paths, or missing
symbols. A successful probe returns `None` in this field.

| Query names | APIs exposed by the [Zig bindings](../src/runtime/cuda/bindings.zig) |
| --- | --- |
| `driver`, `runtime` | Devices, memory, contexts, streams, events, modules, and profiling |
| `nvrtc`, `nvjitlink` | CUDA C++ compilation, PTX linking, cubin output, and diagnostic logs |
| `cublas`, `cublaslt` | GEMM, batched GEMM, matrix layouts, and multiplication descriptors |
| `curand`, `cufft` | Random generators, uniform and normal samples, real and complex FFTs |
| `cusparse`, `cusolver`, `cusolvermg` | CSR matrix-vector products, single-precision Cholesky, and multi-GPU device selection |
| `cudnn`, `cutensor` | Tensor conversions, arithmetic, reductions, descriptors, and execution plans |
| `npps` | NPP 12/13 signal processing, absolute value, and division |
| `nccl` | Communicators, grouped calls, AllReduce, and AllGather |
| `cupti`, `cufile` | Timestamps, activity tracing, file and buffer registration, and direct I/O |

### Loading policies

**Configure once in a fresh process.** A successful explicit configuration
or the first request for a user-space library fixes the policy. The driver
always comes from the system. Probing only `driver` leaves configuration
open. The loader caches successes and failures for the process lifetime.
Restart after changing paths or installing missing libraries.

| Policy | Search order |
| --- | --- |
| `prefer_wheel` (Python default) | Reuse a loaded library with the matching name, then try configured directories, then the system if no candidate exists. A broken candidate reports its load error. |
| `system` (standalone Zig default) | Use system paths only. With no pinned major, try CUDA 13 before CUDA 12. |
| `wheel_only` | Require versioned components and loader-managed dependencies in the configured directories. A matching name already loaded from a different file causes a conflict. The system linker still resolves other dependencies. |

At import, the Python extension records absolute `sys.path` directories
ending in `site-packages` or `dist-packages` in search order. It looks under
`nvidia/cu13/lib`, `nvidia/<component>/lib`, and `cutensor/lib` on first use.
Relative paths and ordinary script directories are excluded. A partial
wheel installation can therefore use system libraries for missing
components under `prefer_wheel`.

To retain those discovered paths and pin the runtime, use
`z.configure_cuda_libraries(major=12)` or `major=13`. To restrict the search
to system CUDA 12, use `z.configure_cuda_libraries(policy="system", major=12)`.
Components with version-specific SONAMEs follow the selected runtime. For
example, CUDA 12 uses `libcublas.so.12`, `libcufft.so.11`, and `libnpps.so.12`.
cuDNN and cuTENSOR share SONAMEs across toolkit generations, so the loader
checks the CUDA build version they report. NVRTC needs a matching major
and minor version of `libnvrtc-builtins.so`.

To replace the discovered directories, supply at least one trusted absolute
path for a wheel policy. Set `nvidia_root` to the NVIDIA package directory.
The loader expands `cu13/lib` and component-specific `lib` subdirectories.
Use `directories` for directories containing shared objects directly.
Replace the example paths with the locations in your installation.

```python
import arvon

arvon.configure_cuda_libraries(
    policy="prefer_wheel",
    nvidia_root="/opt/cuda-wheels/nvidia",
    directories=["/opt/cuda-wheels/cutensor/lib"],
)
```

## Zig runtime

Import [`@import("arvon").cuda`](../src/runtime/cuda.zig) and link libc on
Linux. The runtime loads `libcudart.so` and `libcuda.so.1` dynamically.
Loading a PTX, cubin, or fatbin module is independent of cuBLAS.
The following programs assume your build exposes the `arvon` module as
in [build.zig](../build.zig). If the module uses mimalloc, link it into
the executable as well. Arvon compiles `vendor/mimalloc/src/static.c`
with `vendor/mimalloc/include` on the include path.

Call `cuda.loader.configure` before the first user-space lookup to override
the default system policy. For example, use
`try cuda.loader.configure(.{ .policy = .prefer_wheel, .nvidia_root = "/opt/venv/site-packages/nvidia" });`.

- `cuda.LibraryId.curand.isLoaded()` inspects the current process without loading the library.
- `try cuda.bindings.get(.curand)` returns a cached function table. Check native status codes, handle optional symbols that may be `null`, and release resources you create.
- For other exports, open the library with `const lib = try cuda.LibraryId.curand.open();` and call `try lib.symbol(T, name)`. The type `T` must match the C ABI.

### Compiling CUDA code

NVRTC can compile CUDA C++ to PTX in memory without a GPU.

```zig
const std = @import("std");
const cuda = @import("arvon").cuda;

pub fn main() !void {
    const allocator = std.heap.page_allocator;
    var program = try cuda.nvrtc.Program.init(
        \\extern "C" __global__ void add_one(int *data) {
        \\    data[threadIdx.x] += 1;
        \\}
    , "add.cu");
    defer program.deinit();
    try program.compile(&.{"--gpu-architecture=compute_75"});
    const ptx = try program.ptx(allocator);
    defer allocator.free(ptx);
    std.debug.print("PTX size = {d}\n", .{ptx.len});
}
```

After compilation fails, use `try program.log(allocator)` to read the
diagnostic log. A physical architecture such as `sm_75` enables
`try program.cubin(allocator)`. The caller frees each returned buffer.
The [binding tests](../src/runtime/cuda_bindings_test.zig) also link PTX
through nvJitLink, load the module, and verify results on a selected stream.

### Launching a kernel

This example uploads 257 bytes, launches two blocks, and checks the
downloaded data. The kernel guards the excess threads in the second block.

```zig
const cuda = @import("arvon").cuda;

const ptx =
    \\.version 7.0
    \\.target sm_75
    \\.address_size 64
    \\.visible .entry increment(.param .u64 data, .param .u32 n) {
    \\    .reg .pred p;
    \\    .reg .u32 r<6>;
    \\    .reg .u64 d<2>;
    \\    ld.param.u64 d0, [data];
    \\    ld.param.u32 r0, [n];
    \\    mov.u32 r1, %ctaid.x;
    \\    mov.u32 r2, %ntid.x;
    \\    mov.u32 r3, %tid.x;
    \\    mad.lo.u32 r4, r1, r2, r3;
    \\    setp.ge.u32 p, r4, r0;
    \\    @p bra done;
    \\    cvt.u64.u32 d1, r4;
    \\    add.u64 d1, d0, d1;
    \\    ld.global.u8 r5, [d1];
    \\    add.u32 r5, r5, 1;
    \\    st.global.u8 [d1], r5;
    \\done:
    \\    ret;
    \\}
;

pub fn main() !void {
    const scope = try cuda.Scope.enter(0);
    defer scope.exit();
    var stream = try scope.newStream(.{});
    defer stream.deinit();
    var module = try scope.loadModule(ptx);
    defer module.deinit();
    const kernel = try module.function("increment");
    const n: u32 = 257;
    var host = try scope.allocatePinned(n);
    defer host.deinit();
    const device = try scope.allocate(n);
    defer scope.free(device);

    @memset(host.bytes, 1);
    // If a later submission fails, finish earlier transfers before cleanup.
    errdefer stream.synchronize() catch {};
    try stream.copyAsync(device, host.bytes.ptr, n, .upload);
    try kernel.launch(stream, try cuda.LaunchConfig.forElements(n), .{ device, n });
    try stream.copyAsync(host.bytes.ptr, device, n, .download);
    try stream.synchronize();
    for (host.bytes) |v| if (v != 2) return error.WrongResult;
}
```

### Zig streams and events

| API | Behavior |
| --- | --- |
| `scope.newStream(.{})` | Creates an owned nonblocking stream. Priority defaults to zero. `stream.priority()` returns the actual priority. |
| `scope.defaultStream()`, `scope.borrowStream(handle)` | Borrow a stream. `deinit` preserves the external handle. A non-null handle requires `cuStreamGetCtx`. |
| `stream.query()`, `stream.synchronize()` | Poll or wait for completion. Only pending work returns `false` from a query. Execution errors propagate. |
| `stream.copyAsync`, `copy2DAsync`, `zeroAsync` | Enqueue work. Copy directions are `.upload`, `.download`, and `.local`. Width and pitch are in bytes. |
| `stream.recordEvent(.{})`, `stream.wait(event)` | Record a completion point and enqueue a wait. Reuse an event from `scope.newEvent(.{})` with `event.record(stream)`. |
| `stream.fork()`, `stream.join(other)` | Fork a stream that waits for prior parent work, or queue a wait for prior work on `other`. Both let the host continue. |
| `start.elapsedMs(end)` | Requires two recorded events created with `.timing = true`. Returns `null` while timestamps are pending. Use `end.synchronize()` to wait. |

For raw buffers shared across streams, order every dependency explicitly.
Upload on `parent`, fork with `var worker = try parent.fork();`, launch
on `worker`, then `try parent.join(worker);` before downloading on `parent`.
Synchronize before reading, overwriting, or freeing the buffers. Pageable
host memory can require synchronous staging. Use `scope.allocatePinned`
for asynchronous transfers. When lending Arvon storage to external Zig
streams, synchronize them or join them into the current stream before
returning the storage to Arvon.

### Modules and launch arguments

- `scope.loadModule(image)` and `scope.loadModuleFile(path)` take a complete,
  trusted PTX, cubin, or fatbin image. You can free the original image after
  loading. `module.function(name)` and `module.global(name)` return
  `error.SymbolNotFound` for missing symbols.
- `Function` and `Global` borrow the module. A global's `readAsync` and
  `writeAsync` require a buffer of exactly `global.len` bytes. Inspect
  kernel limits with `kernel.attribute(.max_threads_per_block)` and related
  register and shared memory attributes.
- `LaunchConfig.forElements(n)` uses 256 threads per block. Skip the launch
  for zero elements. Custom launches can set three-dimensional `grid` and
  `block` arrays and `shared_bytes`.
- `kernel.launch` checks the argument count and byte widths of a Zig tuple
  against driver metadata. Give scalar arguments explicit types. The caller
  is responsible for type meaning, pointer accessibility, buffer bounds,
  and kernel bounds checks.
- Without `cuFuncGetParamInfo`, `launch` returns `error.CudaUnavailable`.
  `launchRaw` takes host addresses of argument storage. Match the kernel ABI
  exactly in argument count, order, type, and width.

### Resource lifetime

`Scope.enter` selects a device on the calling thread. `scope.exit()` restores
the previous device or context. Streams, events, and modules borrow their
creation context. Keep external contexts alive. Even on the same GPU,
using a resource from an incompatible context raises `error.DeviceMismatch`.

Use `defer` to release owned resources exactly once. Copying a Zig struct
does not increment a reference count. Stream destruction alone provides no
completion guarantee. On error paths, wait for submitted work before
releasing any dependencies, as in the launch example.

### Library handles and caches

The [handle pool](../src/kernels/cuda/handles.zig) keys handles by library,
device, and primary context. cuBLAS, cuBLASLt, cuDNN, and cuTENSOR each keep
up to eight idle handles. A submission borrows a handle exclusively, uses
the selected stream, and returns the handle after establishing dependencies.
Handles for external contexts live only for that call.

Each [per-handle cache](../src/kernels/cuda/object_cache.zig) holds up to
16 entries with least-recently-used eviction. These include cuBLASLt
algorithms and layouts, cuDNN descriptors, and cuTENSOR plans. Destruction
waits for device completion before releasing cached objects and their owner.

Python clears idle handles on `z.empty_cache()` and interpreter shutdown.
Zig callers can use `arvon.dispatch.kernels.clearIdleHandles()` to retire
idle handles and mark outstanding leases for destruction on return.
`arvon.cuda.memory.emptyCache()` releases idle device memory separately.
