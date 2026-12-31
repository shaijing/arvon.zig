# Free-threaded CPython and native thread safety

Arvon supports the regular and free-threaded builds of CPython 3.13,
3.14 and 3.15. Install the wheel matching both the minor version and the
interpreter ABI. A free-threaded interpreter still uses the `t` ABI when
started with `-X gil=1`.

From a checkout, verify that importing Arvon keeps the GIL disabled.

```sh
uv sync --python 3.15t --extra numpy
.venv/bin/python -I -Werror -c 'import sys; assert not sys._is_gil_enabled(); import arvon; assert not sys._is_gil_enabled()'
zig build test
```

Use the default GIL setting for this check. Forcing `-X gil=0` can mask
an extension that omitted its declaration. The single-phase module
initializer follows the [CPython extension guide](https://docs.python.org/3.15/howto/free-threading-extensions.html#single-phase-initialization).
Regular builds omit the free-threaded API call and the extra Python
mutexes.

## Concurrent tensor operations

Native CPU operations can read the same allocation concurrently. For
example, several threads can call `matmul(a, weight, out=result)` with
one shared weight tensor and a private result per thread. A writable
input can still be read concurrently. Calling `readonly()` is optional.

Writes require exclusive access to the destination allocation, including
in-place updates and `out=`. If a destination aliases an input, Arvon
takes one exclusive lock for that allocation before execution. Slices,
transposes and reversed views share the same lock, even for disjoint
ranges. The lock also follows a direct round trip through an Arvon
DLPack capsule or a Python memoryview whose exporter is an Arvon Tensor.

For example, each `add_` below performs one update under the storage lock.

```python
from concurrent.futures import ThreadPoolExecutor
import arvon as z

x = z.Tensor([0, 0, 0])

def increment(view):
    for _ in range(100):
        view.add_(1)

with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(increment, [x, x[::-1]]))

assert x.tolist() == [200, 200, 200]
```

Use an application lock for a sequence such as `x[0] = x[0] + 1`, a
check followed by a write, or an operation that must exclude all other
access throughout Python callbacks and type conversion. A writable flag
applies to the individual view. Changing it leaves previously created
aliases and exported buffers with their existing permissions.

## Sharing with other code

- Raw pointers, direct access through a memoryview, NumPy and foreign
  DLPack consumers bypass Arvon's locks. Two independent imports of the
  same external allocation can also have separate locks. Coordinate all
  participants when any of them writes, or take an independent copy
  while the data is stable.
- Pass each DLPack capsule to one consumer. Arvon serializes competing
  Arvon imports, but another framework can use a different protocol for
  claiming a capsule. Follow the [CUDA stream handoff](cuda.md#dlpack-handoff)
  rules and complete asynchronous writes before reading from another
  framework.
- Keep input containers stable if construction must reflect one point in
  time. Concurrent edits can yield mixed values or a conversion error.
- Configure libraries, environment variables and custom Python primitives
  before starting workers. Keep CUDA graph capture on its initiating thread
  and coordinate changes to a graph or its bound buffers. Join workers and
  release external consumers before interpreter shutdown.

## Native audit

The review covers the Python extension and its native execution paths.
Direct Zig callers must coordinate access to their own buffers. The audit
assumes a single Python interpreter and valid buffer and DLPack producers.

| Area | Synchronization and ownership |
| --- | --- |
| [Python boundary](../src/python.zig), [constructors](../src/bindings/constructor.zig) and [CUDA discovery](../src/bindings/cuda.zig) | Retain list elements, modules and heap types during use. Snapshot the module search path before borrowing string data. Borrow tuple elements only while holding their owner. |
| [Tensor](../src/tensor.zig) and [storage](../src/storage.zig) | Access guards deduplicate CPU storage roots, select shared or exclusive access, and lock in address order before taking any device lock. Contended waits detach the Python thread state. Locks are released in reverse order. Writable flags use atomic reads and serialized updates. |
| [Dispatch](../src/bindings/dispatch.zig), [mutation](../src/bindings/mutation.zig) and [reads](../src/bindings/properties.zig) | Resolve Python callbacks before locking. Recheck write access at execution. Copy scalar bytes and CPU list snapshots before boxing Python objects. Convert errors to Python exceptions after unlocking. |
| [DLPack](../src/dlpack.zig) and [device transfers](../src/bindings/device.zig) | Claim and rename a capsule in one CPython critical section. A managed export retains its owner. Local reimports reuse the original lock, pending host transfer state and CUDA fence. The device mutex protects completion of pending transfers even when multiple readers share pinned memory. |
| [CPU cache](../src/core/storage_cache.zig), [workers](../src/kernels/cpu/pool.zig) and [BLAS](../src/kernels/cpu/blas.zig) | Cache bins and statistics share a mutex. An atomic owner controls worker slots and scratch buffers. Concurrent pool submissions use private scratch. A busy CBLAS path falls back to native GEMM. |
| [Accelerator control](../src/bindings/cuda_control.zig) and [CUDA runtime](../src/runtime/cuda.zig) | One submission lock spans waits, launches and fence updates, including graph replay. Device execution remains asynchronous. Event descriptors have individual locks. Device selection, streams, precision and capture state are thread-local. |
| [CUDA libraries](../src/runtime/cuda/loader.zig), [memory](../src/runtime/cuda/memory.zig) and [handles](../src/kernels/cuda/handles.zig) | Loader configuration freezes before user-space library lookup. Per-library locks protect initialization. Cache operations protect idle allocations and counters. Handles are leased exclusively. |
| [Metal](../src/runtime/metal.zig) and [pipelines](../src/kernels/metal/compute.zig) | Initialization publishes the runtime atomically. Pipeline creation uses a lock. Native tensor operations share the device submission lock. |
| [Cleanup](../src/main.zig) | Atomic registration installs one process cleanup callback. External DLPack deleters attach to Python before releasing references. |

## Verification

Run [the compatibility script](../scripts/test-python.sh) for CPU and
NumPy tests on all six builds. The [free-threading tests](../tests/test_free_threading.py)
exercise import, alias updates, opposing copies, callbacks, capsule
ownership, mutable inputs, shared matrix reads during writes, aliased
matrix outputs and cache eviction. See the
[shared matmul benchmark](performance.md#shared-cpu-inputs) for a
throughput comparison.

With a visible CUDA device and the matching [CUDA extra](cuda.md#installation-and-device-selection),
`zig build test` also exercises shared events, pinned transfers and
cross-stream updates through a DLPack alias.

The initial audit ran on Linux x86-64 with one CUDA device. C and Zig
agreed on the object layout and synchronization structure sizes on all
three free-threaded builds. Metal received source review only. Multi-GPU
peer transfers and PyTorch interoperability need separate hardware or
dependencies. Stress tests cover sampled schedules and cannot prove
the absence of races.
