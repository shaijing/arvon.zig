"""Compare CPU matmul on shared inputs with or without output reuse."""

import argparse
import math
import os
import platform
from statistics import median
from timeit import Timer


def shape(value):
    try:
        dims = tuple(int(n) for n in value.lower().split("x"))
    except ValueError:
        dims = ()
    if len(dims) not in (1, 3, 4) or min(dims) < 1:
        raise argparse.ArgumentTypeError("expected positive N, MxKxN or BxMxKxN")
    return dims * 3 if len(dims) == 1 else dims


def measure(timers, repeat):
    counts = {}
    samples = {name: [] for name in timers}
    for name, timer in timers.items():
        # Calibrate independently so fast BLAS calls also get a full timing window.
        calls = 1
        while (elapsed := timer.timeit(calls)) < 0.01:
            calls *= min(100, max(2, math.ceil(0.01 / max(elapsed, 1e-9))))
        counts[name] = calls

    order = list(timers)
    for _ in range(repeat):
        for name in order:
            calls = counts[name]
            samples[name].append(timers[name].timeit(calls) / calls)
        order = order[1:] + order[:1]
    return {name: median(times) for name, times in samples.items()}


def bench(dims, args, np, torch, arvon):
    *batch, m, k, n = dims
    rng = np.random.default_rng(42)
    bf16 = args.dtype == "bfloat16"
    dtype = "float32" if bf16 else args.dtype

    # Binary fractions keep dot products exact for typical benchmark sizes.
    def matrix(dims):
        return rng.integers(-16, 17, size=dims).astype(dtype) / 16

    left = matrix((*batch, m, k))
    right = matrix((*batch, k, n))
    expected = left.astype("float64") @ right.astype("float64")
    implementations = [
        ("arvon", arvon.matmul, arvon.Tensor.from_buffer),
        ("NumPy", np.matmul, np.asarray),
        ("PyTorch", torch.matmul, torch.from_numpy),
    ]
    if bf16:
        # Binary fractions are exactly representable in BF16. Only the
        # final output needs to be rounded in the float64 reference.
        expected = torch.from_numpy(expected).bfloat16().float().numpy()
        implementations = [
            (
                "arvon",
                arvon.matmul,
                lambda x: arvon.Tensor.from_buffer(x).astype("bfloat16"),
            ),
            ("PyTorch", torch.matmul, lambda x: torch.from_numpy(x).bfloat16()),
        ]
    elif dtype == "float16":
        expected = expected.astype(dtype)
    timers = {}

    # Transpose after wrapping so BF16 conversion cannot materialize a
    # contiguous copy of the very layout we want to measure.
    def operand(name, wrap, data, layout):
        if layout == "N":
            return wrap(data)
        storage = wrap(data.swapaxes(-1, -2).copy())
        if name == "NumPy":
            return storage.swapaxes(-1, -2)
        return storage.transpose(-1, -2)

    for name, matmul, wrap in implementations:
        if args.library not in ("all", name.lower()):
            continue
        a = operand(name, wrap, left, args.layout[0])
        b = operand(name, wrap, right, args.layout[1])
        scope = {"matmul": matmul, "a": a, "b": b}
        if args.mode == "out":
            out = wrap(np.full(expected.shape, np.nan, dtype=dtype))
            scope["out"] = out
            statement = "matmul(a, b, out=out)"
            matmul(a, b, out=out)
            actual = out
        else:
            statement = "matmul(a, b)"
            actual = matmul(a, b)
        if bf16:
            if str(actual.dtype) not in ("bfloat16", "torch.bfloat16"):
                raise ValueError(f"{name} returned {actual.dtype}")
            actual = actual.astype("float32") if name == "arvon" else actual.float()
        result = np.asarray(actual)
        if result.dtype != left.dtype or result.shape != expected.shape:
            raise ValueError(f"{name} returned {result.dtype} {result.shape}")
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5, err_msg=name)
        timers[name] = Timer(statement, globals=scope)
        timers[name].timeit(args.warmup)

    times = measure(timers, args.repeat)
    flops = 2 * math.prod(dims)
    label = "x".join(map(str, dims))
    for name, seconds in times.items():
        relative = f"{times['arvon'] / seconds:10.2f}x" if len(times) > 1 else ""
        print(
            f"{label:>20}  {name:<8} {seconds * 1e6:12.3f} "
            f"{flops / seconds / 1e9:12.3f} {relative}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=shape,
        nargs="+",
        default=[
            shape(s)
            for s in ("8", "32", "64", "128", "256", "512", "128x256x64", "8x64x64x64")
        ],
        help="N for square matrices, MxKxN or BxMxKxN",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32", "float64"),
        default="float32",
    )
    parser.add_argument(
        "--layout",
        type=str.upper,
        choices=("NN", "TN", "NT", "TT"),
        default="NN",
        help="input layouts for A and B: N for contiguous, T for transposed",
    )
    parser.add_argument("--mode", choices=("out", "alloc"), default="out")
    parser.add_argument(
        "--threads", type=int, default=1, help="CPU thread limit for all libraries"
    )
    parser.add_argument(
        "--library",
        choices=("all", "arvon", "pytorch", "numpy"),
        default="all",
        help="time one library per process to avoid competing worker pools",
    )
    parser.add_argument(
        "--warmup", type=int, default=13, help="calls before calibration"
    )
    parser.add_argument("-r", "--repeat", type=int, default=7)
    args = parser.parse_args()
    if args.library == "numpy" and args.dtype == "bfloat16":
        parser.error("NumPy has no built-in bfloat16 dtype")
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    if args.repeat < 1 or args.threads < 1:
        parser.error("repeat and threads must be positive")

    # BLAS libraries may read their thread limits at import time.
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "ARVON_NUM_THREADS",
    ):
        os.environ[key] = str(args.threads)
    if args.library == "pytorch" or (
        args.library == "arvon" and os.getenv("ARVON_BLAS", "off") == "off"
    ):
        # Keep NumPy's reference BLAS workers out of native GEMM timings.
        # Arvon can use the same thread setting when BLAS is enabled.
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import arvon
    import numpy as np
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    print(
        f"{platform.machine()}  Python {platform.python_version()}  "
        f"NumPy {np.__version__}  PyTorch {torch.__version__}"
    )
    print(
        f"CPU  {args.dtype}  mode={args.mode}  layout={args.layout}  median of {args.repeat} rounds  "
        f"library={args.library}  threads={args.threads}  warmup={args.warmup}"
    )
    if args.library in ("all", "arvon"):
        print(
            f"ARVON_BLAS={os.getenv('ARVON_BLAS', 'off')}  blas_info={arvon.blas_info()}"
        )
    comparison = "vs arvon" if args.library == "all" else ""
    print(
        f"{'[B x] M x K x N':>20}  {'library':<8} {'us/call':>12} "
        f"{'GFLOP/s':>12} {comparison:>11}"
    )
    if args.dtype == "bfloat16" and args.library == "all":
        print("Skipping NumPy (no built-in bfloat16 dtype)")
    with torch.inference_mode():
        for dims in args.sizes:
            bench(dims, args, np, torch, arvon)


if __name__ == "__main__":
    main()
