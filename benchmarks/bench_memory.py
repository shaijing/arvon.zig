"""Compare the cost of allocating, copying and releasing owned CPU Tensors."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from timeit import Timer

ROOT = Path(__file__).resolve().parents[1]


def measure(directory, sizes, batch, repeat):
    # Each variant runs under an isolated interpreter. Never load two copies
    # of the extension (or their allocator state) into the same process.
    sys.path.insert(0, directory)
    import arvon

    results = []
    for size in sizes:
        arvon.empty_cache()
        source = arvon.Tensor.from_buffer(bytearray(size), dtype="uint8")
        timer = Timer(
            "[copy() for _ in items]",
            globals={"copy": source.copy, "items": range(batch)},
        )
        rounds = max(1, min(100_000 // batch, (64 << 20) // (size * batch)))
        timer.timeit(5)
        before = arvon.memory_stats()
        samples = timer.repeat(repeat, rounds)
        after = arvon.memory_stats()
        count = batch * rounds * repeat
        hits = after["cache_hits"] - before["cache_hits"]
        misses = after["cache_misses"] - before["cache_misses"]
        if (
            after["allocated_bytes"] != before["allocated_bytes"]
            or hits + misses != count
        ):
            raise RuntimeError("unexpected storage lifetime or allocation count")
        results.append((median(samples) * 1e9 / (rounds * batch), hits / count))
    print(json.dumps([after["allocator"], bool(after["cache_limit_bytes"]), results]))


def run_variant(mimalloc, cache, args):
    with TemporaryDirectory() as directory:
        package = Path(directory) / "arvon"
        package.mkdir()
        for source in (ROOT / "python/arvon").glob("*.py"):
            shutil.copy(source, package)
        subprocess.run(
            [
                "zig",
                "build",
                "extension",
                "--prefix",
                str(package),
                f"-Dpython={sys.executable}",
                "-Doptimize=ReleaseFast",
                f"-Dmimalloc={str(mimalloc).lower()}",
                f"-Dstorage-cache={str(cache).lower()}",
            ],
            cwd=ROOT,
            check=True,
        )
        output = subprocess.check_output(
            [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                "--worker",
                directory,
                "--repeat",
                str(args.repeat),
                "--batch",
                str(args.batch),
                "--sizes",
                *map(str, args.sizes),
            ],
            text=True,
        )
        name, enabled, results = json.loads(output)
        if enabled != cache or name != ("mimalloc" if mimalloc else "libc"):
            raise RuntimeError(f"unexpected variant {name}, cache={enabled}")
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[64, 1024, 16384, 262144, 1048576]
    )
    parser.add_argument(
        "--batch", type=int, default=8, help="simultaneously live copies"
    )
    parser.add_argument("-r", "--repeat", type=int, default=7)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.repeat, args.batch, *args.sizes) < 1:
        parser.error("sizes, batch and repeat must be positive")
    if args.worker:
        return measure(args.worker, args.sizes, args.batch, args.repeat)

    print(f"Tensor.copy + release, batch={args.batch}, median of {args.repeat} rounds")
    print(
        "cache     bytes     libc ns/op  mimalloc ns/op    speedup   hit rate",
        flush=True,
    )
    for cache in (False, True):
        libc = run_variant(False, cache, args)
        mi = run_variant(True, cache, args)
        for size, (a, ha), (b, hb) in zip(args.sizes, libc, mi, strict=True):
            if ha != hb:
                raise RuntimeError("inconsistent cache hit rates")
            print(
                f"{'on' if cache else 'off':<5}{size:10d}{a:15.1f}{b:16.1f}{a / b:10.2f}x{ha:10.1%}",
                flush=True,
            )


if __name__ == "__main__":
    main()
