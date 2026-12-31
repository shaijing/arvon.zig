# Performance and benchmarks

Run benchmarks from the repository root after [setting up the development
environment](development.md#build-from-source). Build a ReleaseFast
extension for the host CPU before measuring. Keep input construction
outside timed loops unless conversion is the cost you want to measure.

```sh
zig build -Doptimize=ReleaseFast -Dcpu=native
```

| Question | Where to start |
| --- | --- |
| Why does a small view keep a large allocation alive? | [CPU memory](#cpu-memory) |
| How much does creating or copying a tensor cost? | [Allocation and copy benchmarks](#allocation-and-copy-benchmarks) |
| How do layout and call overhead affect small operations? | [Dispatch and reductions](#dispatch-and-reductions) |
| How does the CPU choose a matrix kernel? | [CPU matrix multiplication](#cpu-matrix-multiplication) |
| How do I compare Arvon with NumPy or PyTorch? | [CPU benchmark](#cpu-benchmark) and [CUDA benchmark](#cuda-benchmark) |

## CPU memory

Arvon statically links the bundled mimalloc 3.7.3 by default for its own
native allocations. CPython manages Python objects. Borrowed buffers and
DLPack tensors retain their original release callbacks. Owned CPU tensor
data starts on a 64-byte boundary. A slice or foreign buffer can start at
a different alignment.

The [storage cache](../src/core/storage_cache.zig) can reuse a block after
the last view and exported reference release it. It holds up to 16 MiB
in total and up to 16 blocks per size class. Blocks larger than 1 MiB go
directly back to the allocator. Sizes round up in 64-byte steps through
256 bytes, then use four classes per power-of-two interval.

In this example the four-element view keeps all 4096 bytes of its parent
allocation alive.

```python
import arvon

arvon.empty_cache()
arvon.reset_peak_memory_stats()
before = arvon.memory_stats()["allocated_bytes"]
a = arvon.Tensor(range(1024), "float32")
v = a[:4]
del a
assert arvon.memory_stats()["allocated_bytes"] == before + 4096
del v
print(arvon.memory_stats())
arvon.empty_cache()
```

`memory_stats()` counts each owned CPU tensor allocation once per process.
It excludes foreign data, object metadata, matrix multiplication
workspaces, and [CUDA allocations](cuda.md#memory-statistics).

| Field | Meaning |
| --- | --- |
| `allocator` | Native allocator, normally `mimalloc` |
| `allocated_bytes`, `peak_allocated_bytes` | Logical bytes in live storage and their peak |
| `reserved_bytes`, `peak_reserved_bytes` | Capacity of live and idle blocks including rounding, and its peak |
| `cached_bytes` | Capacity available for reuse |
| `cache_hits`, `cache_misses` | Reuses and new allocations, excluding empty requests |
| `cache_limit_bytes`, `max_block_bytes` | Total and per-block cache limits, both zero when disabled |

`reset_peak_memory_stats()` resets both peaks to their current values
and preserves the hit and miss counters. `empty_cache()` releases idle
CPU blocks, idle GEMM buffers, idle CUDA blocks, and CUDA library handles.
Live storage stays valid. The allocator may retain freed memory, so
resident process memory can remain high.

### Allocation and copy benchmarks

```sh
zig build bench-alloc
.venv/bin/python benchmarks/bench_memory.py --sizes 64 1024 16384 262144 1048576 --batch 8 -r 7
```

[bench_alloc.zig](../benchmarks/bench_alloc.zig) compares 64-byte-aligned
allocation and release in libc and mimalloc. It holds 16 blocks at a time
without touching the payload. [bench_memory.py](../benchmarks/bench_memory.py)
builds all four [allocator and cache configurations](development.md#build-options)
in temporary directories and runs each in a separate process. It times
`Tensor.copy()` and release, including Python calls and data movement.
Sizes are bytes and `--batch` controls how many copies coexist. Neither
benchmark replaces the local extension. Both report medians and the ratio
of libc time to mimalloc time.

## Dispatch and reductions

[bench_dispatch.py](../benchmarks/bench_dispatch.py) compares operators,
methods, and module functions on prebuilt FP32 tensors. It also measures
`out=`, scalar arguments, reversed slices, and broadcasting. Compare
thread limits in separate processes.

```sh
ARVON_NUM_THREADS=1 .venv/bin/python benchmarks/bench_dispatch.py
ARVON_NUM_THREADS=8 .venv/bin/python benchmarks/bench_dispatch.py
```

[bench_batch.py](../benchmarks/bench_batch.py) compares `sum` and
`sum_squares` on reusable standard-library arrays, includes conversion
from a list in a separate test, and compares module functions with
methods on a prebuilt tensor. If the input is a Python list and you
only need one sum, include Python's built-in `sum(data)` in the comparison.

```sh
.venv/bin/python benchmarks/bench_batch.py
.venv/bin/python benchmarks/bench_batch.py --sizes 8 1024 1000000 -r 3
```

Each group verifies results, warms up, rotates execution order, and
reports median times over nine rounds by default. `ns/call` measures a
call and `ns/item` averages over elements. `speedup` divides the first
row's time by the current row's time. Values above one favor the current row.

## CPU matrix multiplication

### Optional CPU BLAS

CPU `@` and `matmul` use Zig by default. To try a system BLAS, set
`ARVON_BLAS` before starting Python. No BLAS headers, link flags, or
Python packages are required.

| `ARVON_BLAS` | Behavior |
| --- | --- |
| Unset or `off` | Use the built-in kernels without loading BLAS. |
| `auto` | Prefer a threaded OpenBLAS build on Linux, then another OpenBLAS build or system CBLAS. On macOS, try Accelerate before OpenBLAS. |
| `pthread`, `openmp`, `serial` | Require the specified OpenBLAS threading model. Use Zig if no matching library is found. |
| Absolute path | Try only that shared library. It must implement LP64 CBLAS with 32-bit integer arguments. |

On Linux, automatic selection tries `libopenblasp`, `libopenblas`, then
`libopenblaso`. Arvon checks `openblas_get_parallel()` because the generic
library name can refer to any threading model. A pthread build with a
one-thread limit still reports `pthread`.

```sh
ARVON_BLAS=auto python -c 'import arvon as z; print(z.blas_info())'
ARVON_BLAS=pthread OPENBLAS_NUM_THREADS=8 python -c 'import arvon as z; print(z.blas_info())'
ARVON_BLAS=openmp OMP_NUM_THREADS=8 python -c 'import arvon as z; print(z.blas_info())'
```

The [loader](../src/runtime/blas.zig) caches the first probe, including
failure, for the life of the process. `blas_available()` returns true when
at least one supported GEMM routine is available. The Zig equivalent is
`arvon.blasAvailable()`. A missing library or routine falls back to Zig.
`blas_info()` returns `None` when BLAS is disabled or unavailable. Otherwise,
it returns a dictionary with `threading` and `num_threads`. Each field is
`None` if the provider lacks the corresponding OpenBLAS query. The reported
thread count is the configured limit. Small products can use fewer threads.

The [CBLAS path](../src/kernels/cpu/blas.zig) uses `sgemm`, `dgemm`,
`cgemm`, and `zgemm` for matching `float32`, `float64`, `complex64`, and
`complex128` operands respectively. It accepts aligned row-major matrices,
transposes, and padded rows. Each batch entry gets one call, including
when an operand broadcasts across batches. Unsupported strides, dimensions
outside the CBLAS integer range, and other dtypes use Zig. While one
Arvon call is using CBLAS, concurrent matrix products use Zig to avoid
sharing scratch memory in serial BLAS implementations.

BLAS manages its own threads. Set `OPENBLAS_NUM_THREADS` for pthread builds
or `OMP_NUM_THREADS` for OpenMP builds before starting Python.
`ARVON_NUM_THREADS` controls the built-in Zig kernels. A single-threaded
BLAS can be slower than the built-in parallel kernel. Compare the same
[benchmark](#cpu-benchmark) with `ARVON_BLAS=off` and `ARVON_BLAS=auto`.
Floating-point rounding can differ across kernels.

### Built-in GEMM

Arvon implements [blocked GEMM](../src/kernels/cpu/gemm.zig) in Zig for
matching FP16, BF16, FP32, and FP64 inputs without an external BLAS.
It reads contiguous data along the contraction axis directly or converts
it with SIMD. Narrow products can use a zero-padded right panel with
bounded output stores. Very small narrow products, mixed types, and
targets without a suitable vector width use the generic path.

For compatible FP32 and FP64 products with one output row or column,
the [matrix-vector kernel](../src/kernels/cpu/gemv.zig) skips packing.
It shares a vector load across four dot products when the contraction
axis is contiguous. When the output axis is contiguous, it broadcasts
each vector element across a strip of the matrix. Each worker computes
complete outputs. SIMD dot products group terms differently from a
scalar sum, so rounding can differ.

### Layout and instruction selection

The standard kernel packs the right matrix in column panels. A microkernel
handles up to six rows and two vectors per row. The compiler selects
instructions for the target CPU. Rebuild host-optimized binaries before
moving them to a machine with a different instruction set.

| Path | Selection and behavior |
| --- | --- |
| [Small matrices](../src/kernels/cpu/small.zig) | With dense final two axes and a column count divisible by the vector width, the kernel can read the right matrix directly. Each of M, K, and N must be at most 192 for FP32 or 128 for FP64. Batch strides can be negative or broadcast. |
| [AVX2](../src/kernels/cpu/avx2.zig) | Register tiles cover up to 6 × 16 FP32 or 6 × 8 FP64 values. Transposed inputs can use 8 × 8 FP32 or 4 × 4 FP64 block transposes. Half inputs first widen to FP32. |
| [Half and BF16](../src/kernels/cpu/half.zig) | Convert blocks to FP32, keep FP32 accumulators through the entire contraction, and round on writeback. Scratch use is at most 384 KiB per worker. |
| [AVX-512](../src/kernels/cpu/isa.zig) | LLVM builds targeting AVX-512F can use 512-bit vectors for up to 6 × 32 FP32 or 6 × 16 FP64 values. AVX-512 BF16 enables `VDPBF16PS` and `VCVTNEPS2BF16`. |

When the left matrix has a non-unit contraction stride, the kernel packs
each row and depth block once for reuse across column panels. This includes
transposed, reversed, and sliced inputs. Packing takes up to 384 KiB per worker
for FP32 and 768 KiB for FP64. Half inputs reuse their scratch buffers.
For tiny BF16 values, kernels can correct hardware conversion or use FP32
fused multiply-add to preserve underflow behavior. Fused arithmetic can
round differently from separate multiplication and addition.

On Linux, [cache detection](../src/kernels/cpu/cache.zig) reads CPU 0's
L1 data, L2, and L3 sizes from sysfs on first use. Blocking depends on
cache size, vector width, and accumulator type. The contraction block
has at most 256 elements and the row block at most 384 rows. Full-precision
column blocking considers available L2 and per-worker L3. The kernel
balances depth blocks to reduce short final passes over the output.
Defaults are 32 KiB L1, 512 KiB L2, and no L3 constraint.

### Threads and shared packing

`ARVON_NUM_THREADS` caps Arvon worker threads including the caller.
The usual default is 8. Large GEMMs on Arrow Lake-S can use more cores
by default, as described below. The maximum is 32. Set it to 1 to run serially.
Previously created idle threads remain available. Large elementwise
operations and matrix multiplication share a [worker pool](../src/kernels/cpu/pool.zig).
Workers start on demand, spin briefly before sleeping, and exit at
interpreter shutdown. A child process recreates the pool after `fork`.

The [scheduler](../src/kernels/cpu/schedule.zig) estimates work from
batch size, M, K, N, dtype, and vector width. It keeps small jobs on the
caller and prefers whole matrices when enough batches exist. It groups
tiny consecutive matrices or splits larger ones by rows or columns to
limit repeated packing. Workers can take remaining tasks from other
queues. One worker accumulates each output tile over the entire K axis.

On Linux, a build targeting Intel Arrow Lake-S (`-Dcpu=native` on that
host) defaults to the available physical cores for eligible FP32 and
FP64 products. This requires both performance and efficiency cores in
the caller's CPU affinity mask, a single matrix pair, M and N at least
256, K at least 128, and `M × N × K >= 256³`. The left matrix must have
unit stride along rows or the contraction axis.

When the thread count exceeds the number of available performance cores,
these products use a fixed two-dimensional grid of output tiles instead
of online tuning. Faster cores can pick up extra tiles. Transposed left
matrices use wider tiles to reuse packed rows. For left matrices with
contiguous rows and a row stride of at least 16 KiB divisible by 4 KiB,
the scheduler assigns adjacent tiles to different workers so they can
reuse the same rows in the shared cache. Workers pack contiguous right
panels locally and can share strided panels. Setting
`ARVON_NUM_THREADS` to the performance core count or less keeps the
standard schedule.

- [Shared packing](../src/kernels/cpu/panels.zig) lets workers read the
  same packed right matrix. A fully broadcast right matrix needs one
  copy. The budget is 8 MiB per call. Larger jobs or allocation failures
  use per-worker packing. Every call reads the current input values.
- The pool retains up to 24 MiB of 64-byte-aligned worker scratch and
  8 MiB for shared panels. Nested or contended calls can use independent
  temporary buffers.
- On Linux, [core selection](../src/kernels/cpu/topology.zig) respects the
  caller's allowed CPUs, preferring distinct physical performance cores
  before efficiency cores and SMT siblings. It avoids the caller's core
  where possible and leaves the caller's affinity unchanged. Other systems
  use the OS scheduler.

### Autotuning

For eligible dense FP32 and FP64 inputs with a whole number of vectors
per row, [online tuning](../src/kernels/cpu/tune.zig) starts at
`B × M × K × N >= 262144`. Candidates include the default schedule,
changing the partition axis, packing small matrices, shortening the
contraction block, and software prefetch. For full panels with a right
row stride of at least 1024 bytes, prefetch can read eight rows ahead.

The first call warms up. Later calls interleave up to four strategies
with three samples each. Each call executes one product. Within 13 calls
the tuner chooses by median time, favoring the default for close results.
Each calling thread caches up to 31 choices. A slot collision restarts
tuning. Set `ARVON_GEMM_AUTOTUNE=0` to use the hardware and shape defaults
without timing candidates.

## Matrix multiplication benchmarks

Both scripts use `M × K` and `K × N` inputs. For a batch of size B the
estimated operation count is `2 × B × M × K × N`. Use the following
options to compare equivalent work.

| Option | Meaning |
| --- | --- |
| `--sizes 128 128x256x64 8x64x64x64` | Square size, `MxKxN`, or `BxMxKxN` |
| `--layout NN` | Each letter describes the left or right operand. `N` is contiguous, `T` is a transposed view. `TN` transposes the left layout while preserving logical values. |
| `--mode out` | Reuse output storage. Use `alloc` to include output allocation. |
| `--dtype float32` | Also accepts `float16`, `bfloat16`, and `float64`. |
| `--warmup`, `-r` | Warm-up calls per shape and measurement rounds. Both scripts default to seven rounds. |

### CPU benchmark

[bench_matmul.py](../benchmarks/bench_matmul.py) compares Arvon, NumPy,
and PyTorch. This Linux x86_64 example loads the comparison packages in
a temporary environment without changing the project's dependencies.

```sh
PYTHONPATH=python uv run --no-project --python .venv/bin/python \
    --with numpy==2.5.5 --with torch==2.10.0+cpu \
    --index https://download.pytorch.org/whl/cpu \
    python benchmarks/bench_matmul.py
```

The default run uses one thread, FP32, contiguous inputs, and preallocated
output. It validates results, warms up 13 times to allow tuning, rotates
execution order, and excludes input setup and conversion. It reports
median microseconds per call, GFLOP/s, and the ratio of Arvon time to
each implementation's time. BF16 runs skip the NumPy comparison.

Use `--threads 4` to request four threads for Arvon, BLAS, and PyTorch.
For multithreaded runs, use separate processes with `--library arvon`,
`--library pytorch`, or `--library numpy` to reduce interference between
thread pools. The default is `--library all`.

To measure the native matrix-vector and narrow matrix paths alongside a
square product, run the following with the comparison packages installed.

```sh
ARVON_BLAS=off PYTHONPATH=python python benchmarks/bench_matmul.py \
    --library arvon --threads 8 --sizes 512x1024x1 1x1024x512 512x1024x7 1024
```

To compare native Zig with pthread OpenBLAS on a 24-core host, run
each backend in a fresh process with the same thread count.

```sh
for backend in off pthread; do
    ARVON_BLAS=$backend PYTHONPATH=python python benchmarks/bench_matmul.py \
        --library arvon --threads 24 --sizes 256 512 1024 1536 2048
done
```

### Shared CPU inputs

Use [bench_shared_matmul.py](../benchmarks/bench_shared_matmul.py) to
measure independent Python callers on a free-threaded interpreter. Each
caller uses one native thread, its own left operand and a preallocated
output. The right operand is private, shared across callers, or shared
through a read-only view. The script disables external BLAS and autotuning
and needs only Arvon.

```sh
uv run --isolated --python 3.14t python benchmarks/bench_shared_matmul.py --workers 4
```

The table reports total matrix products per second. A shared/private
ratio near 100% means readers sustained similar throughput in both
cases. Sharing an output would require exclusive access to its storage.
See [thread safety](thread-safety.md) for aliasing and synchronization.

### CUDA benchmark

[bench_cuda_matmul.py](../benchmarks/bench_cuda_matmul.py) requires
[CUDA support](cuda.md#installation-and-device-selection) and CUDA-enabled
PyTorch in the same Python environment. Run on an idle GPU and use the
default stream for both libraries.

```sh
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --dtype float16 --sizes 1024 2048 4096
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --precision high --layout NT --mode alloc
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --sizes 1024x4096x1024 512x4096x1024 256x4096x2048 128x8192x512
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --batch-mode shared-rhs --sizes 128x32x64x64
PYTHONPATH=python python benchmarks/bench_cuda_matmul.py --batch-mode cross --sizes 16x32x64x64
```

The script creates matching random inputs, copies them through DLPack
into each library's own device storage, and validates the results before
timing. Defaults are device 0, FP32, `--precision highest`, and reused
outputs. `--precision high` allows TF32 for FP32 inputs.

For four-dimensional size specifications, `--batch-mode paired` matches
corresponding matrices. `shared-rhs` and `shared-lhs` reuse one matrix
on the indicated side. `cross` broadcasts `(B, 1, M, K)` with
`(1, B, K, N)` and produces B² products.

Each shape gets ten warm-up calls, automatic iteration calibration, and
seven alternating rounds. Change these with `--warmup`, `--iterations`,
and `-r`. Select a GPU with `--device`. CUDA events measure the loop on
the default stream, including submission gaps. The report gives median
microseconds per call, TFLOP/s, and `Torch/Arvon`. A ratio above one
means Arvon took less time.
