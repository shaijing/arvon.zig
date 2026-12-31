"""Measure CPU matmul throughput with private or shared right operands."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Barrier
from time import perf_counter


def bench(z, pool, n, workers, repeat):
    def matrix(value):
        return z.Tensor([value], "float32").expand(n, n).copy()

    left = [matrix(i + 1) for i in range(workers)]
    out = [matrix(0) for _ in range(workers)]
    private = [matrix(1) for _ in range(workers)]
    cases = {
        "private": private,
        "shared": [private[0]] * workers,
        "readonly": [private[0].readonly()] * workers,
    }

    def multiply(i, rhs, count, ready=None):
        a, b, c = left[i], rhs[i], out[i]
        matmul = z.matmul
        if ready is not None:
            ready.wait()
        start = perf_counter()
        for _ in range(count):
            matmul(a, b, out=c)
        return start, perf_counter()

    # Size the timed region per caller, excluding startup and validation.
    for i in range(workers):
        multiply(i, private, 2)
    count = 1
    while True:
        start, end = multiply(0, private, count)
        if end - start >= 0.01:
            break
        count *= 2

    samples = {name: [] for name in cases}
    order = list(cases)
    for _ in range(repeat):
        for name in order:
            ready = Barrier(workers, timeout=30)
            jobs = [
                pool.submit(multiply, i, cases[name], count, ready)
                for i in range(workers)
            ]
            spans = [job.result() for job in jobs]
            elapsed = max(b for _, b in spans) - min(a for a, _ in spans)
            samples[name].append(workers * count / elapsed)
            for i, c in enumerate(out):
                if c[0, 0] != (i + 1) * n:
                    raise ValueError(f"Incorrect result for {name}, worker {i}")
        order = order[1:] + order[:1]
    rates = {name: median(values) for name, values in samples.items()}
    print(
        f"{n:6d}  {rates['private']:12,.0f}  {rates['shared']:12,.0f}  "
        f"{rates['readonly']:12,.0f}  {rates['shared'] / rates['private']:12.1%}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 128, 256, 512])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("-r", "--repeat", type=int, default=9)
    args = parser.parse_args()
    if min(args.workers, args.repeat, *args.sizes) <= 0:
        parser.error("workers, repeat and sizes must be positive")

    # Measure Python caller concurrency independently of kernel parallelism.
    os.environ.update(ARVON_NUM_THREADS="1", ARVON_BLAS="off", ARVON_GEMM_AUTOTUNE="0")
    import arvon

    print(
        f"CPython {sys.version.split()[0]}  GIL={sys._is_gil_enabled()}  "
        f"{args.workers} callers  FP32 matmuls/s  median of {args.repeat} rounds"
    )
    print("     N       private        shared      readonly  shared/private")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n in args.sizes:
            bench(arvon, pool, n, args.workers, args.repeat)


if __name__ == "__main__":
    main()
