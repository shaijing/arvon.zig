"""Storage accounting and ownership at the Python boundary."""

import ctypes
import gc
import unittest

import arvon


class MemoryTests(unittest.TestCase):
    def setUp(self):
        gc.collect()
        arvon.empty_cache()
        arvon.reset_peak_memory_stats()
        self.addCleanup(arvon.empty_cache)
        self.start = arvon.memory_stats()

    def test_owned_alignment_views_and_peaks(self):
        self.assertIn(self.start["allocator"], ("libc", "mimalloc"))
        a = arvon.Tensor(range(73), "uint8")
        self.assertEqual(ctypes.addressof(ctypes.c_char.from_buffer(a)) % 64, 0)
        view = a[1:]
        del a
        first = arvon.memory_stats()
        self.assertEqual(first["allocated_bytes"], self.start["allocated_bytes"] + 73)
        self.assertGreaterEqual(
            first["reserved_bytes"], self.start["reserved_bytes"] + 73
        )
        copy = view.copy()
        peak = arvon.memory_stats()
        self.assertEqual(peak["peak_allocated_bytes"], first["allocated_bytes"] + 72)
        self.assertEqual(peak["peak_reserved_bytes"], peak["reserved_bytes"])
        del copy
        self.assertEqual(
            arvon.memory_stats()["peak_allocated_bytes"], peak["allocated_bytes"]
        )
        arvon.empty_cache()
        self.assertEqual(view.tolist(), list(range(1, 73)))
        arvon.reset_peak_memory_stats()
        current = arvon.memory_stats()
        self.assertEqual(current["allocated_bytes"], first["allocated_bytes"])
        self.assertEqual(current["peak_allocated_bytes"], current["allocated_bytes"])
        self.assertEqual(current["peak_reserved_bytes"], current["reserved_bytes"])
        del view
        arvon.empty_cache()
        final = arvon.memory_stats()
        self.assertEqual(final["allocated_bytes"], self.start["allocated_bytes"])
        self.assertEqual(final["reserved_bytes"], self.start["reserved_bytes"])

    def test_external_empty_and_dlpack_lifetime(self):
        raw = bytearray(64)
        borrowed = arvon.Tensor.from_buffer(raw)
        imported = arvon.Tensor.from_dlpack(borrowed)
        empty = arvon.Tensor()
        self.assertEqual(empty.numel(), 0)
        self.assertEqual(arvon.memory_stats(), self.start)
        imported[1] = 7
        self.assertEqual(raw[1], 7)
        owner = borrowed.copy()
        pinned = arvon.Tensor.from_dlpack(owner)
        del owner
        arvon.empty_cache()
        self.assertEqual(
            arvon.memory_stats()["allocated_bytes"], self.start["allocated_bytes"] + 64
        )
        self.assertEqual(pinned[1], 7)
        del pinned
        self.assertEqual(
            arvon.memory_stats()["allocated_bytes"], self.start["allocated_bytes"]
        )

    def test_reuse_and_disabled_cache(self):
        src = arvon.Tensor.from_buffer(bytearray(101))
        a = src.copy()
        a.fill_(5)
        del a
        freed = arvon.memory_stats()
        enabled = bool(freed["cache_limit_bytes"])
        self.assertEqual(freed["cached_bytes"] > 0, enabled)
        b = src.copy()
        self.assertEqual(b.tolist(), [0] * 101)
        live = arvon.memory_stats()
        self.assertEqual(live["cache_hits"] - self.start["cache_hits"], int(enabled))
        self.assertEqual(
            live["cache_misses"] - self.start["cache_misses"], 2 - int(enabled)
        )
        self.assertEqual(live["cached_bytes"], 0)
        with memoryview(b) as exported:
            del b
            arvon.empty_cache()
            self.assertEqual(exported.nbytes, 101)
            self.assertEqual(
                arvon.memory_stats()["allocated_bytes"],
                self.start["allocated_bytes"] + 101,
            )
        self.assertEqual(
            arvon.memory_stats()["allocated_bytes"], self.start["allocated_bytes"]
        )

    def test_gemm_scratch_reuse_after_clear(self):
        # Alternate sizes and values to exercise growing and reusing scratch.
        for n in (32, 128, 48, 256, 64):
            a = arvon.Tensor([2], "float16").expand(n, n).copy().T
            b = arvon.Tensor([3], "float16").expand(n, n).copy()
            out = b.copy()
            before = arvon.memory_stats()["allocated_bytes"]
            for value in (0, 1, 2):
                b.fill_(value)
                arvon.matmul(a, b, out=out)
                self.assertEqual(out.min().item(), 2 * value * n)
                self.assertEqual(out.max().item(), 2 * value * n)
                if value == 1:
                    arvon.empty_cache()
                self.assertEqual(arvon.memory_stats()["allocated_bytes"], before)
