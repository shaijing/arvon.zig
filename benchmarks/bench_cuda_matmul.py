"""Compare eager Arvon and PyTorch CUDA matmul on identical resident inputs."""

import argparse
import math
from statistics import median

from bench_matmul import shape


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=shape,
        nargs="+",
        default=[
            shape(s)
            for s in (
                "128",
                "512",
                "1024",
                "2048",
                "4096",
                "1024x4096x1024",
                "32x128x128x128",
            )
        ],
        help="N, MxKxN or BxMxKxN",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32", "float64"),
        default="float32",
    )
    parser.add_argument(
        "--precision",
        choices=("highest", "high"),
        default="highest",
        help="float32 math policy (high allows TF32)",
    )
    parser.add_argument(
        "--layout", type=str.upper, choices=("NN", "NT", "TN", "TT"), default="NN"
    )
    parser.add_argument(
        "--batch-mode",
        choices=("paired", "shared-rhs", "shared-lhs", "cross"),
        default="paired",
        help="BxMxKxN only. Cross broadcasts (B,1,M,K) with (1,B,K,N)",
    )
    parser.add_argument("--mode", choices=("out", "alloc"), default="out")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("-r", "--repeat", type=int, default=7)
    parser.add_argument(
        "--iterations", type=int, help="calls per sample (default: auto)"
    )
    args = parser.parse_args()
    if (
        args.device < 0
        or min(args.warmup, args.repeat) < 1
        or (args.iterations is not None and args.iterations < 1)
    ):
        parser.error("device must be nonnegative and all counts must be positive")
    if args.dtype != "float32" and args.precision != "highest":
        parser.error("--precision high only applies to float32")
    if args.batch_mode != "paired" and any(len(d) != 4 for d in args.sizes):
        parser.error("broadcast batch modes require explicit BxMxKxN sizes")
    return args


def measure(torch, calls, args):
    # Both runtimes submit to the same legacy default stream. A single pair
    # of events measures the entire loop, including gaps between submissions.
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)

    def sample(call, count):
        start.record()
        for _ in range(count):
            call()
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) * 1000 / count

    for call in calls:
        for _ in range(args.warmup):
            call()
    torch.cuda.synchronize()
    start.record()
    stop.record()
    stop.synchronize()
    count = args.iterations
    if count is None:
        # Target at least 20 ms on the faster implementation.
        fastest = min(sample(call, 5) for call in calls)
        count = min(10000, math.ceil(20000 / max(fastest, 1)))
    samples = [[], []]
    for i in range(args.repeat):
        for j in (i % 2, 1 - i % 2):
            samples[j].append(sample(calls[j], count))
    return count, median(samples[0]), median(samples[1])


def bench(dims, args, torch, z):
    *batch, m, k, n = dims
    dtype = getattr(torch, args.dtype)

    lhs = rhs = batch
    if args.batch_mode == "shared-rhs":
        rhs = ()
    elif args.batch_mode == "shared-lhs":
        lhs = ()
    elif args.batch_mode == "cross":
        lhs, rhs = (*batch, 1), (1, *batch)
        batch = batch * 2

    def operands(batch, rows, cols, layout, scale):
        x = torch.randn((*batch, rows, cols), device="cuda", dtype=torch.float32)
        x = x.mul_(scale).to(dtype)
        if layout == "T":
            x = x.transpose(-1, -2).contiguous()
        # Borrow only during setup. A foreign allocation can force a sync
        # on every Arvon operation. Copy before taking the transposed view.
        y = z.Tensor.from_dlpack(x).copy()
        if layout == "T":
            return x.transpose(-1, -2), y.transpose(-1, -2)
        return x, y

    a, x = operands(lhs, m, k, args.layout[0], 1 / math.sqrt(k))
    b, y = operands(rhs, k, n, args.layout[1], 1)
    if args.mode == "out":
        t_out = torch.empty((*batch, m, n), dtype=dtype, device="cuda")
        z_out = z.matmul(x, y)
        calls = (
            lambda: z.matmul(x, y, out=z_out),
            lambda: torch.matmul(a, b, out=t_out),
        )
    else:
        calls = (lambda: z.matmul(x, y), lambda: torch.matmul(a, b))

    actual = torch.from_dlpack(calls[0]())
    expected = calls[1]()
    # Inputs are scaled so output entries have unit standard deviation.
    tol = {"float64": 1e-10, "float32": 1e-4, "float16": 3e-3, "bfloat16": 2e-2}[
        args.dtype
    ]
    if args.precision == "high":
        tol = 1e-2
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    del actual, expected

    count, arvon_us, torch_us = measure(torch, calls, args)
    # FLOPs per microsecond divided by 1e6 gives TFLOP/s.
    work = 2 * math.prod(batch) * m * k * n / 1e6
    label = "x".join(map(str, (*batch, m, k, n)))
    print(
        f"{label:>21} {count:6d} {arvon_us:11.3f} {torch_us:11.3f} "
        f"{work / arvon_us:11.3f} {work / torch_us:11.3f} {torch_us / arvon_us:8.3f}x",
        flush=True,
    )


def main():
    args = arguments()
    import arvon as z

    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise SystemExit(
            "Install a CUDA-enabled PyTorch build to run this benchmark"
        ) from exc

    if not torch.cuda.is_available() or not z.cuda.is_available():
        raise SystemExit("Arvon and PyTorch both require CUDA and cuBLAS")
    torch.cuda.set_device(args.device)
    z.cuda.set_device(args.device)
    if torch.cuda.current_stream().cuda_stream or z.cuda.current_stream().cuda_stream:
        raise SystemExit("Run with both libraries on the default CUDA stream")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision(args.precision)
    z.set_float32_matmul_precision(args.precision)
    print(
        f"cuda:{args.device} {torch.cuda.get_device_name()} | PyTorch {torch.__version__} "
        f"| Arvon {z.cuda_libraries('cublas')['cublas']['soname']}"
    )
    print(
        f"{args.dtype} precision={args.precision} layout={args.layout} mode={args.mode} batch={args.batch_mode} "
        f"warmup={args.warmup} repeat={args.repeat} | median CUDA event time"
    )
    print(
        f"{'[B×]M×K×N':>21}  calls    Arvon µs    Torch µs  Arvon TF/s  Torch TF/s Torch/Arvon"
    )
    with torch.inference_mode():
        for dims in args.sizes:
            bench(dims, args, torch, z)


if __name__ == "__main__":
    main()
