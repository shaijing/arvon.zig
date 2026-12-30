"""Compare reductions on prebuilt arrays and the cost of starting with a list."""

import argparse
import platform
from array import array
from statistics import median
from timeit import Timer

import arvon


def py_sum(values):
    total = 0
    for x in values:
        total += x
    return total


def py_squares(values):
    total = 0
    for x in values:
        total += x * x
    return total


def sum_generator(values):
    return sum(x * x for x in values)


def convert_and_sum(values):
    return arvon.sum(array("q", values))


def build_and_sum(values):
    return arvon.Tensor(values).sum()


def compare(label, values, functions, repeat):
    def scalar(result):
        return result.item() if isinstance(result, arvon.Tensor) else result

    expected = scalar(functions[0](values))
    timers = {}
    for fn in functions:
        if scalar(fn(values)) != expected:
            raise ValueError(f"{fn.__name__} failed for {label}, n={len(values)}")
        timer = Timer("f(xs)", "f, xs = case", globals={"case": (fn, values)})
        timer.timeit(3)
        timers[fn] = timer

    # Limit total work for small arrays while keeping several calls for large ones.
    calls = max(3, min(100_000, 500_000 // len(values)))
    samples = {fn: [] for fn in functions}
    order = list(functions)
    for _ in range(repeat):
        for fn in order:
            samples[fn].append(timers[fn].timeit(calls) * 1e9 / calls)
        order = order[1:] + order[:1]

    print(f"\n{label}, n={len(values):,}, {calls:,} calls/round")
    print(f"{'function':<18} {'ns/call':>12} {'ns/item':>10} {'speedup':>10}")
    for fn, times in samples.items():
        ns = median(times)
        speedup = median(samples[functions[0]]) / ns
        name = "arvon.sum" if fn is arvon.sum else fn.__qualname__
        print(f"{name:<18} {ns:12.1f} {ns / len(values):10.2f} {speedup:9.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-r", "--repeat", type=int, default=9)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 8, 64, 1024, 1_000_000])
    args = parser.parse_args()
    if args.repeat < 1 or min(args.sizes) < 1:
        parser.error("repeat and sizes must be positive")

    print(platform.python_implementation(), platform.python_version(), platform.machine())
    print(f"Median of {args.repeat} rounds; speedup relative to first row")
    for size in args.sizes:
        data = [i % 2001 - 1000 for i in range(size)]
        values = array("q", data)
        compare("sum(array)", values, [sum, py_sum, arvon.sum], args.repeat)
        compare("squares(array)", values, [py_squares, sum_generator, arvon.sum_squares], args.repeat)
        compare("sum(list) including conversion", data, [sum, convert_and_sum, build_and_sum], args.repeat)
        native = arvon.Tensor(data)
        compare("sum(prebuilt Tensor)", native, [arvon.sum, arvon.Tensor.sum], args.repeat)


if __name__ == "__main__":
    main()
