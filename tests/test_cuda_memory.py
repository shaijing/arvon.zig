"""CUDA allocator, transfer ordering and storage ownership."""

import unittest

import arvon as z


class AllocatorControlTests(unittest.TestCase):
    def test_invalid_allocator(self):
        with self.assertRaises(ValueError):
            z.configure_cuda_allocator("invalid")
        with self.assertRaises(ValueError):
            z.cuda_can_access_peer(-1, 0)

    def test_cpu_dtype_and_copy(self):
        x = z.Tensor([1, 2], "int32")
        self.assertIs(x.to(dtype="int32", non_blocking=True), x)
        self.assertEqual(x.to(dtype="float32").dtype, "float32")
        self.assertIsNot(x.to(copy=True, dtype="int32"), x)
        self.assertFalse(x.is_pinned())
        self.assertIs(x.cpu(non_blocking=True), x)


@unittest.skipUnless(z.cuda_available(), "CUDA required")
class CudaMemoryTests(unittest.TestCase):
    def setUp(self):
        z.configure_cuda_allocator("native")
        z.empty_cache()

    def tearDown(self):
        z.configure_cuda_allocator("native")
        z.empty_cache()

    def test_size_classes_keep_logical_extent(self):
        x = z.Tensor(range(65), "float32").cuda()
        self.assertEqual(x.nbytes, 260)
        del x
        freed = z.cuda_memory_stats()
        self.assertEqual(freed["cached_bytes"], 320)
        y = z.Tensor(range(79), "float32").cuda()
        live = z.cuda_memory_stats()
        self.assertEqual(live["cache_hits"], freed["cache_hits"] + 1)
        self.assertEqual(live["cached_bytes"], 0)
        self.assertEqual(y.nbytes, 316)
        self.assertEqual(y.tolist(), list(range(79)))
        z.empty_cache()
        self.assertEqual(y[78], 78)

    def test_stream_reuse_and_page_locked_transfers(self):
        x = z.Tensor(range(4096), "float32").reshape(64, 64)
        pinned = x.T.pin_memory()
        self.assertIs(pinned.pin_memory(), pinned)
        self.assertTrue(pinned[1:].is_pinned())
        self.assertTrue(pinned.is_contiguous())
        expected = x.T.tolist()
        for backend in ("native", "cudaMallocAsync"):
            with self.subTest(backend=backend):
                z.configure_cuda_allocator(backend=backend)
                self.assertEqual(z.cuda_memory_stats()["backend"], backend)
                a, b = z.cuda.Stream(), z.cuda.Stream()
                with z.cuda.stream(a):
                    y = pinned.cuda(non_blocking=True)
                    y.record_stream(a)
                with z.cuda.stream(b):
                    clone = y.copy()
                    del y
                    temp = pinned.to("cuda", non_blocking=True)
                    temp.zero_()
                    clone.record_stream(b)
                with z.cuda.stream(a):
                    cpu = clone.cpu(non_blocking=True)
                    del clone
                del a, b
                self.assertTrue(cpu.is_pinned())
                self.assertEqual(memoryview(cpu).tolist(), expected)
                self.assertEqual(temp[0, 1], 0)
                temp.copy_(pinned, non_blocking=True)
                self.assertEqual(temp.tolist(), expected)
                with self.assertRaises(ValueError):
                    temp.pin_memory()
                x.copy_(temp, non_blocking=True)
                self.assertEqual(x.tolist(), expected)
                if backend == "cudaMallocAsync":
                    self.assertGreater(z.cuda_memory_stats()["async_allocations"], 0)

    def test_capture_defers_unrelated_frees(self):
        for backend in ("native", "cudaMallocAsync"):
            z.configure_cuda_allocator(backend)
            graph = z.cuda.CUDAGraph()
            stream = z.cuda.Stream()
            x = z.Tensor([[2.0]], "float32").cuda()
            y = x.copy()
            temp = x.copy()
            pending = x.cpu(non_blocking=True)
            before = z.cuda_memory_stats()["allocated_bytes"]
            with z.cuda.stream(stream):
                z.matmul(x, x, out=y)
                with z.cuda.graph(graph, stream):
                    del temp, pending
                    z.matmul(x, x, out=y)
            self.assertEqual(z.cuda_memory_stats()["allocated_bytes"], before - 4)
            graph.replay()
            self.assertEqual(y.item(), 4.0)
            graph.reset()

    def test_reuse_pending_host_transfer_on_another_stream(self):
        x = z.Tensor(range(512), "float32").reshape(16, 32)
        with z.cuda.stream(z.cuda.Stream()):
            host = x.cuda().cpu(non_blocking=True)
        with z.cuda.stream(z.cuda.Stream()):
            first = host.cuda(non_blocking=True)
        with z.cuda.stream(z.cuda.Stream()):
            second = host[:, ::-1].cuda(non_blocking=True)
        del host
        self.assertEqual(first.tolist(), x.tolist())
        self.assertEqual(second.tolist(), x[:, ::-1].tolist())

    def test_capture_rejects_untracked_owners(self):
        host = z.Tensor([1, 2, 3], "float32").pin_memory()
        gpu = host.cuda()
        graph = z.cuda.CUDAGraph()
        for operation in (lambda: gpu.copy_(host, non_blocking=True),
                          lambda: gpu.cpu(non_blocking=True),
                          lambda: host.cuda(), z.empty_cache):
            with self.assertRaisesRegex(RuntimeError, "capture"), z.cuda.graph(graph):
                operation()
            self.assertFalse(z.cuda.is_current_stream_capturing())
        self.assertEqual(gpu.tolist(), host.tolist())

    def test_peer_copy(self):
        self.assertFalse(z.cuda_can_access_peer(0, 0))
        if z.cuda.device_count() < 2 or not z.cuda_can_access_peer(1, 0):
            self.skipTest("requires CUDA peer access between two devices")
        x = z.Tensor(range(12), "float32").reshape(3, 4)
        y = x.cuda(0).T.to("cuda:1", non_blocking=True)
        self.assertEqual(y.device, "cuda:1")
        self.assertEqual(y.tolist(), x.T.tolist())
