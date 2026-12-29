"""Measure end-to-end integer addition from Python."""

import argparse
import platform
from statistics import median
from timeit import Timer

import zigo


def py_add(a, b):
    return a + b


def benchmark(a, b, number, repeat):
    expected = a + b
    if not (py_add(a, b) == zigo.add(a, b) == expected):
        raise ValueError(f"Results differ for {a} + {b}")

    # Bind operands and functions outside the timed loop to avoid constant
    # folding and give both function calls the same lookup cost.
    timers = {"a + b": Timer("a + b", "a, b = pair", globals={"pair": (a, b)})}
    for name, fn in [("py_add", py_add), ("zigo.add", zigo.add)]:
        timers[name] = Timer(
            "add(a, b)",
            "a, b = pair; add = fn",
            globals={"pair": (a, b), "fn": fn},
        )

    samples = {name: [] for name in timers}
    for timer in timers.values():
        timer.timeit(10_000)

    # Rotate the order to spread out effects of CPU frequency changes.
    order = list(timers)
    for _ in range(repeat):
        for name in order:
            samples[name].append(timers[name].timeit(number) * 1e9 / number)
        order = order[1:] + order[:1]

    baseline = median(samples["py_add"])
    print(f"\n{a} + {b} = {expected}")
    print(f"{'expression':<12} {'median ns/op':>14} {'min ns/op':>12} {'time / py_add':>15}")
    for name, times in samples.items():
        elapsed = median(times)
        print(f"{name:<12} {elapsed:14.2f} {min(times):12.2f} {elapsed / baseline:14.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--number", type=int, default=1_000_000)
    parser.add_argument("-r", "--repeat", type=int, default=9)
    args = parser.parse_args()
    if args.number < 1 or args.repeat < 1:
        parser.error("number and repeat must be positive")

    print(platform.python_implementation(), platform.python_version(), platform.machine())
    print(f"{args.repeat} rounds of {args.number:,} operations per expression")
    for a, b in [(40, 2), (1234, 5678), (2**60, 2**59)]:
        benchmark(a, b, args.number, args.repeat)


if __name__ == "__main__":
    main()
