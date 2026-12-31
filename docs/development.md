# Building and testing Arvon

## Build from source

Use CPython 3.13, 3.14, or 3.15 with matching development headers and
Zig 0.17.1 on `PATH`. Run the commands below from the repository root.
The checkout defaults to regular CPython 3.13. For a free-threaded
interpreter, see [thread safety](thread-safety.md).

```sh
uv sync
.venv/bin/python -c 'from arvon import Tensor; assert Tensor([40, 2]).sum().item() == 42'
zig build test
```

`uv sync` performs an editable install. [setup.py](../setup.py) asks Zig
to build a ReleaseFast extension in `python/arvon/`. Importing `arvon`
loads `arvon._native`. For a regular source installation, use
`python -m pip install .`.

[build.zig](../build.zig) reads the header directories and extension
suffix from the selected interpreter's `sysconfig`. Zig's `translate-c`
expands `PyModuleDef_HEAD_INIT` from that interpreter's `Python.h`.
Each minor version and threading ABI loads its own `_native` binary.
For example, a CPython 3.13 wheel uses `cp313-cp313` for the regular
build and `cp313-cp313t` for the free-threaded build.

Zig uses `.venv/bin/python` by default. Select a different version with
`uv sync --python 3.15`, or use `zig build test -Dpython=/path/to/python`
to keep the current virtual environment. If a system interpreter lacks
`Python.h`, install its development package or use a uv-managed interpreter.

After editing native code, rebuild the in-place extension and start a
new Python process. A process that already imported the module keeps
its loaded binary.

```sh
zig build
PYTHONPATH=python .venv/bin/python -m unittest discover -s tests -v
```

For a managed rebuild and test run, use
`uv run python -m unittest discover -s tests`. Add `--extra numpy` to
`uv sync` or `uv run` for NumPy tests. To force an editable reinstall,
use `uv sync --reinstall-package arvon` with any extras you need.

### Build options

| Goal | Direct Zig build | Setuptools environment |
| --- | --- | --- |
| Optimize for performance | `-Doptimize=ReleaseFast` | Default |
| Use libc instead of bundled mimalloc | `-Dmimalloc=false` | `ARVON_MIMALLOC=false` |
| Disable the CPU tensor storage cache | `-Dstorage-cache=false` | `ARVON_STORAGE_CACHE=false` |

The allocator and cache switches are independent build-time choices.
For runtime thread limits and tuning, see [performance](performance.md).

## Test coverage

From a source checkout, run the [CPython compatibility tests](../scripts/test-python.sh)
to build and test the installed package on all six interpreter builds.
The script uses isolated uv environments with NumPy, hides CUDA devices,
and leaves `.venv` unchanged.

```sh
./scripts/test-python.sh
```

`zig build test` runs native Zig tests and Python integration tests.
Zig unit tests live alongside the implementation. Python tests use
`unittest` in [tests/](../tests/). The verbose command above shows the
reason for each Python skip.

- Run with `CUDA_VISIBLE_DEVICES=""` to exercise CPU behavior without
  a visible CUDA device.
- For CUDA, select [one of the CUDA extras](cuda.md#installation-and-device-selection).
  Check device availability and [library bindings](cuda.md#library-discovery).
  Standalone Zig tests use the system loader, while Python also discovers
  installed NVIDIA wheels. If only the Zig tests skip CUDA, check the
  dynamic linker and its library search paths.
- Metal tests require macOS and a Metal device. Peer-copy tests require
  two compatible CUDA devices. NumPy and PyTorch interoperability tests
  require their respective Python packages.

See [operator regression checks](op.md#regression-checks) for targeted
tests and [benchmarks](performance.md) for measuring performance changes.

## Source layout

| Location | What to look for |
| --- | --- |
| [python/arvon/](../python/arvon/) | Public exports, context managers, transforms, and custom registration |
| [src/main.zig](../src/main.zig) and [src/python.zig](../src/python.zig) | The `PyInit__native` entry point, module methods, and reusable CPython helpers |
| [src/tensor.zig](../src/tensor.zig), [src/dimensions.zig](../src/dimensions.zig), and [src/bindings/](../src/bindings/) | Tensor objects, shape and index parsing, method and numeric slots, construction, views, mutation, and device transfers |
| [src/dtype.zig](../src/dtype.zig), [src/bfloat16.zig](../src/bfloat16.zig), and [src/complex.zig](../src/complex.zig) | Numeric representations, promotion, conversion, and arithmetic |
| [src/core/](../src/core/) and [src/storage.zig](../src/storage.zig) | Shape, layout, iteration, device resources, and ownership of Python-backed storage |
| [src/buffer.zig](../src/buffer.zig), [src/scalar.zig](../src/scalar.zig), and [src/dlpack.zig](../src/dlpack.zig) | Python buffer formats and permissions, scalar conversions, and DLPack import and export |
| [src/dispatch/](../src/dispatch/) and [src/ops/](../src/ops/) | Primitive and kernel registries, abstract evaluation, device selection, and execution plans |
| [src/kernels/](../src/kernels/) and [src/runtime/](../src/runtime/) | CPU, CUDA, and Metal implementations and accelerator runtimes |
| [csrc/cuda/](../csrc/cuda/) and [csrc/metal/](../csrc/metal/) | NVTX support, embedded CUDA sources and NVRTC test kernels, and Metal shaders |
| [src/root.zig](../src/root.zig) | Public Zig API and native test entry point |

For dependency boundaries and instructions on adding an operator,
see [extending the built-ins](op.md#extending-the-built-ins).

## Build distributions

```sh
uv build
```

Setuptools uses [MANIFEST.in](../MANIFEST.in) to include native sources
and guides in the source distribution. The default build produces a
source archive and a platform-specific wheel in `dist/`.

To build a wheel for each supported CPython version, run

```sh
for version in 3.13 3.13t 3.14 3.14t 3.15 3.15t; do
    uv build --wheel --python "$version"
done
```

On glibc-based Linux, the wheel build targets glibc 2.35 and a baseline
CPU. `setup.py` sets the corresponding manylinux platform tag. Editable
installs and ordinary `zig build` runs instead target the host CPU.
Use `auditwheel show` to inspect actual shared-library dependencies.
The symbol requirements it detects can imply an older glibc minimum
than the declared tag.

### Install a wheel

Match the CPython ABI, operating system, and architecture to the wheel
filename. Installing a matching wheel requires no Zig compiler. For
example, on Linux x86_64 with CPython 3.13 and glibc 2.35 or newer, run
the following from the checkout after building.

```sh
python -m pip install ./dist/arvon-0.1.0-cp313-cp313-manylinux_2_35_x86_64.whl
```

### Verify a release

Inspect the platform tag and test the wheel in an isolated interpreter
so the checkout cannot shadow the installed package.

```sh
wheel=./dist/arvon-0.1.0-cp313-cp313-manylinux_2_35_x86_64.whl
uvx auditwheel show "$wheel"
unzip -p "$wheel" '*.dist-info/WHEEL'
uv run --isolated --no-project --python 3.13 --with "$wheel" \
  python -I -c 'from arvon import Tensor; assert Tensor([40, 2]).sum().item() == 42'
```

Before publishing, confirm the target registry, project name, and upload
permissions. Preview the upload with `uv publish --dry-run "$wheel"`.
Publish only the verified artifact with `uv publish "$wheel"`.
