"""Storage accounting and ownership at the Python boundary."""

import ctypes
import gc
import unittest

import zigo


class MemoryTests(unittest.TestCase):
    def setUp(self):
        gc.collect()
        zigo.empty_cache()
        zigo.reset_peak_memory_stats()
        self.addCleanup(zigo.empty_cache)
        self.start = zigo.memory_stats()

    def test_owned_alignment_views_and_peaks(self):
        self.assertIn(self.start["allocator"], ("libc", "mimalloc"))
        a = zigo.Tensor(range(73), "uint8")
        self.assertEqual(ctypes.addressof(ctypes.c_char.from_buffer(a)) % 64, 0)
        view = a[1:]
        del a
        first = zigo.memory_stats()
        self.assertEqual(first["allocated_bytes"], self.start["allocated_bytes"] + 73)
        self.assertGreaterEqual(
            first["reserved_bytes"], self.start["reserved_bytes"] + 73
        )
        copy = view.copy()
        peak = zigo.memory_stats()
        self.assertEqual(peak["peak_allocated_bytes"], first["allocated_bytes"] + 72)
        self.assertEqual(peak["peak_reserved_bytes"], peak["reserved_bytes"])
        del copy
        self.assertEqual(
            zigo.memory_stats()["peak_allocated_bytes"], peak["allocated_bytes"]
        )
        zigo.empty_cache()
        self.assertEqual(view.tolist(), list(range(1, 73)))
        zigo.reset_peak_memory_stats()
        current = zigo.memory_stats()
        self.assertEqual(current["allocated_bytes"], first["allocated_bytes"])
        self.assertEqual(current["peak_allocated_bytes"], current["allocated_bytes"])
        self.assertEqual(current["peak_reserved_bytes"], current["reserved_bytes"])
        del view
        zigo.empty_cache()
        final = zigo.memory_stats()
        self.assertEqual(final["allocated_bytes"], self.start["allocated_bytes"])
        self.assertEqual(final["reserved_bytes"], self.start["reserved_bytes"])

    def test_external_empty_and_dlpack_lifetime(self):
        raw = bytearray(64)
        borrowed = zigo.Tensor.from_buffer(raw)
        imported = zigo.Tensor.from_dlpack(borrowed)
        empty = zigo.Tensor()
        self.assertEqual(empty.numel(), 0)
        self.assertEqual(zigo.memory_stats(), self.start)
        imported[1] = 7
        self.assertEqual(raw[1], 7)
        owner = borrowed.copy()
        pinned = zigo.Tensor.from_dlpack(owner)
        del owner
        zigo.empty_cache()
        self.assertEqual(
            zigo.memory_stats()["allocated_bytes"], self.start["allocated_bytes"] + 64
        )
        self.assertEqual(pinned[1], 7)
        del pinned
        self.assertEqual(
            zigo.memory_stats()["allocated_bytes"], self.start["allocated_bytes"]
        )

    def test_reuse_and_disabled_cache(self):
        src = zigo.Tensor.from_buffer(bytearray(101))
        a = src.copy()
        a.fill_(5)
        del a
        freed = zigo.memory_stats()
        enabled = bool(freed["cache_limit_bytes"])
        self.assertEqual(freed["cached_bytes"] > 0, enabled)
        b = src.copy()
        self.assertEqual(b.tolist(), [0] * 101)
        live = zigo.memory_stats()
        self.assertEqual(live["cache_hits"] - self.start["cache_hits"], int(enabled))
        self.assertEqual(
            live["cache_misses"] - self.start["cache_misses"], 2 - int(enabled)
        )
        self.assertEqual(live["cached_bytes"], 0)
        with memoryview(b) as exported:
            del b
            zigo.empty_cache()
            self.assertEqual(exported.nbytes, 101)
            self.assertEqual(
                zigo.memory_stats()["allocated_bytes"],
                self.start["allocated_bytes"] + 101,
            )
        self.assertEqual(
            zigo.memory_stats()["allocated_bytes"], self.start["allocated_bytes"]
        )

    def test_gemm_scratch_reuse_after_clear(self):
        # Alternate sizes and values to exercise growing and reusing scratch.
        for n in (32, 128, 48, 256, 64):
            a = zigo.Tensor([2], "float16").expand(n, n).copy().T
            b = zigo.Tensor([3], "float16").expand(n, n).copy()
            out = b.copy()
            before = zigo.memory_stats()["allocated_bytes"]
            for value in (0, 1, 2):
                b.fill_(value)
                zigo.matmul(a, b, out=out)
                self.assertEqual(out.min(), 2 * value * n)
                self.assertEqual(out.max(), 2 * value * n)
                if value == 1:
                    zigo.empty_cache()
                self.assertEqual(zigo.memory_stats()["allocated_bytes"], before)
