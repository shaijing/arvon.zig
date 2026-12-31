"""Exercise the extension in a free-threaded interpreter, including aliases."""

import os
import subprocess
import sys
import sysconfig
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import arvon as z


def parallel(work, count=4):
    barrier = threading.Barrier(count, timeout=15)

    def start(i):
        barrier.wait()
        return work(i)

    with ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(start, range(count)))


@unittest.skipUnless(
    sysconfig.get_config_var("Py_GIL_DISABLED"), "requires free-threaded CPython"
)
class FreeThreadingTests(unittest.TestCase):
    def test_import_keeps_gil_disabled(self):
        # A forced -X gil=0 would mask a missing declaration in PyInit.
        env = os.environ.copy()
        env.pop("PYTHON_GIL", None)
        subprocess.run(
            [
                sys.executable,
                "-Werror",
                "-c",
                """
import sys
assert not sys._is_gil_enabled()
import arvon
assert not sys._is_gil_enabled()
assert arvon.Tensor([40, 2]).sum().item() == 42
""",
            ],
            env=env,
            check=True,
            timeout=30,
        )

    def test_updates_through_aliases(self):
        root = z.Tensor([0] * 257)
        capsule = root.__dlpack__(max_version=(1, 0), copy=False)
        aliases = [
            root,
            root[::-1],
            z.Tensor.from_buffer(memoryview(root)[::-1]),
            z.Tensor.from_dlpack(capsule),
        ]

        def update(i):
            view = aliases[i]
            for _ in range(100):
                if i % 2:
                    z.add(view, 1, out=view)
                else:
                    view.add_(1)

        parallel(update)
        self.assertEqual(root.tolist(), [400] * 257)

    def test_opposing_copies_and_consistent_snapshots(self):
        a, b = (z.Tensor([v] * 1024) for v in (1, 2))

        def copy_or_read(i):
            for _ in range(80):
                if i == 0:
                    a.copy_(b)
                elif i == 1:
                    b[:] = a[::-1]
                elif i == 2:
                    a.fill_(1)
                    b.fill_(2)
                else:
                    self.assertEqual(len(set(a.tolist())), 1)
                    self.assertIn(b.sum().item(), (1024, 2048))
                    self.assertIn(z.sum(memoryview(a)).item(), (1024, 2048))
                    self.assertEqual(len(set(z.Tensor(memoryview(b)).tolist())), 1)

        parallel(copy_or_read)

    def test_shared_matmul_readers_and_writer(self):
        n = 96
        weight = z.Tensor([1.0], "float32").expand(n, n).copy()
        views = [weight.readonly(), weight.T, z.Tensor.from_buffer(memoryview(weight))]
        ready = threading.Barrier(4, timeout=15)

        def multiply_or_fill(i):
            left = z.Tensor([1.0], "float32").expand(n, n).copy()
            out = left.copy()
            for step in range(40):
                ready.wait()
                if i == 3:
                    weight.fill_(2 if step % 2 == 0 else 1)
                else:
                    z.matmul(left, views[i], out=out)
                    # Every product must see one complete generation of B.
                    self.assertIn(out.sum().item(), (n**3, 2 * n**3))

        parallel(multiply_or_fill)

    def test_matmul_out_alias_is_exclusive(self):
        # Each multiplication shifts the columns right by one. Lost updates
        # through a reimported output change the final permutation.
        n = 32
        x = z.Tensor(range(n), "float32").expand(n, n).copy()
        out = z.Tensor.from_dlpack(x.__dlpack__(max_version=(1, 0), copy=False))
        shift = z.Tensor(
            [[int(j == (i + 1) % n) for j in range(n)] for i in range(n)], "float32"
        )

        def update(_):
            for _ in range(23):
                z.matmul(x, shift, out=out)

        parallel(update)
        self.assertEqual(x.tolist(), [[(i - 4 * 23) % n for i in range(n)]] * n)

    def test_scalar_callback_before_storage_lock(self):
        x = z.Tensor([1])
        ready = threading.Barrier(2, timeout=10)

        class Index:
            def __index__(self):
                ready.wait()
                return x.item()

        parallel(lambda _: x.add_(Index()), 2)
        self.assertIn(x.item(), (3, 4))

    def test_writable_rechecked_after_callback(self):
        x = z.Tensor([1])
        ready = threading.Barrier(2, timeout=10)

        class Index:
            def __index__(self):
                ready.wait()
                ready.wait()
                return 2

        def run(i):
            if i:
                ready.wait()
                x.writable = False
                ready.wait()
            else:
                with self.assertRaises(ValueError):
                    x.fill_(Index())

        parallel(run, 2)
        self.assertEqual(x.item(), 1)

    def test_single_dlpack_consumer(self):
        for version in (None, (1, 0)):
            capsule = z.Tensor(range(32)).__dlpack__(max_version=version)

            def consume(_, capsule=capsule):
                try:
                    return z.Tensor.from_dlpack(capsule)
                except BufferError:
                    return None

            winners = [x for x in parallel(consume, 8) if x is not None]
            self.assertEqual(len(winners), 1)
            self.assertEqual(winners[0].tolist(), list(range(32)))

    def test_mutable_sequence_inference(self):
        class Index:
            def __index__(self):
                return 7

        values = [Index() for _ in range(32)]

        def work(i):
            for _ in range(100):
                if i == 0:
                    values[:] = [Index() for _ in range(32)]
                else:
                    self.assertEqual(z.Tensor(values).sum().item(), 224)

        parallel(work)

    def test_independent_work_and_cache_eviction(self):
        def compute(i):
            a = z.Tensor([i + 1] * (128 * 128), "float32").reshape(128, 128)
            for _ in range(10):
                c = a @ a.T
                self.assertEqual(c[0, 0], 128 * (i + 1) ** 2)
                z.empty_cache()
                self.assertGreaterEqual(z.memory_stats()["allocated_bytes"], a.nbytes)

        parallel(compute)

    @unittest.skipUnless(z.cuda_available(), "requires CUDA")
    def test_cuda_dlpack_cross_stream_updates(self):
        x = z.Tensor([0] * 1024, "float32").cuda()
        alias = z.Tensor.from_dlpack(x.__dlpack__(max_version=(1, 0), copy=False))
        one = z.Tensor([1], "float32").cuda()

        def update(i):
            with z.cuda.stream(z.cuda.Stream()):
                for _ in range(25):
                    (x if i % 2 else alias).add_(one)

        parallel(update)
        self.assertEqual(x.tolist(), [100] * 1024)

    @unittest.skipUnless(z.cuda_available(), "requires CUDA")
    def test_readers_of_one_pending_download(self):
        device = z.Tensor(range(4096), "float32").cuda()
        for _ in range(8):
            pending = device.cpu(non_blocking=True)
            views = [pending, pending[:], pending[::-1], pending.readonly()]
            totals = parallel(lambda i, views=views: views[i].sum().item())
            self.assertEqual(totals, [sum(range(4096))] * 4)

    @unittest.skipUnless(z.cuda_available(), "requires CUDA")
    def test_shared_cuda_and_pinned_storage(self):
        host = z.Tensor(range(512), "float32").pin_memory()
        event = z.cuda.Event()
        device = host.cuda()

        def transfer(_):
            with z.cuda.stream(z.cuda.Stream()) as stream:
                for _ in range(8):
                    device.copy_(host, non_blocking=True)
                    event.record(stream)
                    event.query()
                    result = device.cpu(non_blocking=True)
                    self.assertEqual(result[-1], 511)
                    self.assertEqual(host[0], 0)

        parallel(transfer)
        event.synchronize()
