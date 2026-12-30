"""Run fork and interpreter shutdown checks away from the main test runner."""

import os
import signal
import subprocess
import sys
import unittest
import warnings
from pathlib import Path


def probe(package_root):
    sys.path.insert(0, package_root)
    import arvon

    def threads():
        return set(os.listdir("/proc/self/task"))

    def exercise():
        for limit in ("2", "1", "2"):
            os.environ["ARVON_NUM_THREADS"] = limit
            arvon.add(x, 2, out=y)
            assert y[0] == y[-1] == 3
            arvon.matmul(a, a, out=out)
            assert out[0, 0] == out[-1, -1] == 128
            assert a.copy().shape == a.shape

    # Strided copies also use the shared pool. Keep setup single-threaded
    # so exercise() is the first call allowed to start a worker.
    os.environ["ARVON_NUM_THREADS"] = "1"
    x = arvon.Tensor([1], "float32").expand(524_288)
    y = x.copy()
    a = arvon.Tensor([1], "float16").expand(128, 128).copy()
    out = a.copy()
    initial = threads()
    exercise()
    pooled = threads()
    assert len(pooled - initial) == 1
    exercise()
    assert threads() == pooled

    # Only this thread survives fork. The child must use a fresh worker
    # and both interpreters must finalize without waiting on stale handles.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if child == 0:
        signal.alarm(8)
        exercise()
        assert len(threads()) == 2
        return
    assert os.waitpid(child, 0) == (child, 0)
    exercise()
    assert threads() == pooled


class ThreadPoolTests(unittest.TestCase):
    @unittest.skipUnless(
        sys.platform == "linux"
        and os.path.isdir("/proc/self/task")
        and len(os.sched_getaffinity(0)) >= 2,
        "requires Linux procfs and two CPUs",
    )
    def test_reuse_fork_and_shutdown(self):
        import arvon

        subprocess.run(
            [
                sys.executable,
                "-I",
                __file__,
                "--probe",
                Path(arvon.__file__).resolve().parents[1],
            ],
            timeout=15,
            check=True,
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(sys.argv[2])
    else:
        unittest.main()
