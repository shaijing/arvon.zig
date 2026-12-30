"""Measure prebuilt float32 tensors across operator entry points and layouts."""

import argparse
from array import array
from statistics import median
from timeit import Timer

import arvon


def bench(n, repeat):
    a = arvon.Tensor.from_buffer(array("f", [1.25]) * n)
    b = arvon.Tensor.from_buffer(array("f", [2.5]) * n)
    out = a.copy()
    reverse = a[::-1]
    rows = a.reshape(n, 1)
    broadcast = b[:1].reshape(1, 1)
    out_rows = out.reshape(n, 1)
    cases = {
        "a + b": lambda: a + b,
        "a.add(b)": lambda: a.add(b),
        "arvon.add(a,b)": lambda: arvon.add(a, b),
        "out": lambda: arvon.add(a, b, out=out),
        "scalar": lambda: arvon.add(a, 2.5, out=out),
        "reversed": lambda: arvon.add(reverse, b, out=out),
        "broadcast": lambda: arvon.add(rows, broadcast, out=out_rows),
    }
    calls = max(1, min(20_000, 1_000_000 // n))
    for label, fn in cases.items():
        out.zero_()
        if fn().sum().item() != 3.75 * n:
            raise ValueError(f"incorrect result in {label}")
        samples = Timer(fn).repeat(repeat=repeat, number=calls)
        ns = median(samples) * 1e9 / calls
        print(f"{n:>10,}  {label:<16} {ns:>12.1f} {ns / n:>12.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[1, 17, 4096, 2**20 + 3]
    )
    parser.add_argument("-r", "--repeat", type=int, default=5)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.repeat < 1:
        parser.error("sizes and repeat must be positive")
    print(f"{'elements':>10}  {'entry/layout':<16} {'ns/call':>12} {'ns/element':>12}")
    for n in args.sizes:
        bench(n, args.repeat)


if __name__ == "__main__":
    main()
