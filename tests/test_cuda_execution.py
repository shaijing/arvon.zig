"""Precision, vendor dispatch and stream-aware DLPack interchange."""

import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor

import arvon as z


class Precision(unittest.TestCase):
    def test_thread_local_policy(self):
        original = z.get_float32_matmul_precision()
        self.addCleanup(z.set_float32_matmul_precision, original)
        z.set_float32_matmul_precision("high")
        with ThreadPoolExecutor(1) as pool:
            self.assertEqual(pool.submit(z.get_float32_matmul_precision).result(), "highest")
        with self.assertRaises(ValueError):
            z.set_float32_matmul_precision("fast")
        self.assertEqual(z.get_float32_matmul_precision(), "high")


@unittest.skipUnless(z.cuda_available(), "requires CUDA and cuBLAS")
class Execution(unittest.TestCase):
    def test_npp_follows_device_and_stream(self):
        if not z.cuda_libraries("npps")["npps"]["bindings"]:
            self.skipTest("requires NPP")
        devices = range(z.cuda.device_count())
        original = z.cuda.current_device()
        for device in (*devices, *reversed(devices)):
            with self.subTest(device=device), z.cuda.stream(z.cuda.Stream(device)):
                x = z.Tensor([-2, 4], "float32").cuda()
                self.assertEqual(x.device, f"cuda:{device}")
                self.assertEqual(((x + 1) * 2).tolist(), [-2, 10])
                self.assertEqual(abs(x).tolist(), [2, 4])
                self.assertEqual((x / x).tolist(), [1, 1])
            self.assertEqual(z.cuda.current_device(), original)

    def test_bf16_rounding_and_stream_order(self):
        if not z.cuda_libraries("cudnn")["cudnn"]["bindings"]:
            self.skipTest("requires cuDNN")
        values = [1 + 2**-8, 1 + 3 * 2**-8, -0.0, float("inf"), float("-inf")]
        for dtype in ("float32", "float64"):
            x = z.Tensor(values * 53, dtype)
            with z.cuda.stream(z.cuda.Stream()):
                result = x.cuda().astype("bfloat16")
            with z.cuda.stream(z.cuda.Stream()):
                widened = result.astype(dtype)
            self.assertEqual(widened.tolist(), x.astype("bfloat16").tolist())

    def test_cuda_autocast(self):
        if not z.cuda_libraries("cudnn")["cudnn"]["bindings"]:
            self.skipTest("requires cuDNN")
        a = z.Tensor([[1, 2], [3, 4]], "float32")
        x = a.cuda()
        for dtype in ("bfloat16", "float16"):
            with z.cuda.stream(z.cuda.Stream()), z.autocast(dtype, device="cuda"):
                self.assertEqual((a @ a).dtype, "float32")
                self.assertEqual(z.explain("matmul", x, x)["compute_dtype"], "float32")
                result = x @ x
                self.assertEqual(result.dtype, dtype)
                with z.autocast(None):
                    self.assertEqual((x @ x).dtype, "float32")
                self.assertEqual((x @ x).dtype, dtype)
            self.assertEqual(result.tolist(), [[7, 10], [15, 22]])
            self.assertEqual(x.dtype, "float32")

    def test_precision_and_layout(self):
        self.addCleanup(z.set_float32_matmul_precision, z.get_float32_matmul_precision())
        x = z.Tensor(range(12), "float32").view(3, 4).cuda()
        y = z.Tensor(range(8), "float32").view(2, 4).cuda().transpose(0, 1)
        for mode in ("highest", "high", "medium"):
            z.set_float32_matmul_precision(mode)
            for _ in range(2):
                result = x @ y
                self.assertEqual(result.dtype, "float32")
                self.assertEqual(result.tolist(), [[14, 38], [38, 126], [62, 214]])
        z.empty_cache()
        self.assertEqual((x @ y).tolist(), result.tolist())

    def test_rectangular_workspace_lifetime(self):
        # Long contractions can select split-K. The exact algorithm and byte
        # count depend on the device, driver and cuBLASLt release.
        m, k, n = 128, 8192, 512

        def ones(rows, cols):
            data = array("f", [1]) * (rows * cols)
            return z.Tensor.from_buffer(data).view(rows, cols).cuda()

        x, y, out = ones(m, k), ones(k, n), ones(m, n)
        streams = [z.cuda.Stream(), z.cuda.Stream()]
        before = z.cuda.memory_stats()["allocated_bytes"]
        for stream in streams:
            with z.cuda.stream(stream):
                z.matmul(x, y, out=out)
        self.assertEqual(z.cuda.memory_stats()["allocated_bytes"], before)
        self.assertEqual(out[-1, -1], k)

        graph = z.cuda.CUDAGraph()
        with z.cuda.graph(graph, stream=streams[1]):
            z.matmul(x, y, out=out)
        z.cuda.empty_cache()
        with z.cuda.stream(streams[0]):
            x.fill_(2)
            out.zero_()
            graph.replay()
        self.assertEqual(out[0, 0], 2 * k)
        self.assertEqual(out[-1, -1], 2 * k)

    def test_dlpack_streams(self):
        x = z.Tensor([[1, 2], [3, 4]], "float32").cuda()
        producer = z.cuda.Stream()
        consumer = z.cuda.Stream()
        streams = []

        class Legacy:
            def __dlpack_device__(self):
                return x.__dlpack_device__()

            def __dlpack__(self, *, stream):
                streams.append(stream)
                with z.cuda.stream(producer):
                    return (x @ x).__dlpack__(stream=stream)

        with z.cuda.stream(consumer):
            value = z.Tensor.from_dlpack(Legacy())
        self.assertEqual(streams, [consumer.cuda_stream])
        self.assertEqual(value.tolist(), [[7, 10], [15, 22]])
        for stream in (1, 2, -1):
            capsule = x.__dlpack__(stream=stream)
            self.assertEqual(z.Tensor.from_dlpack(capsule).tolist(), x.tolist())

    def test_capture_by_value(self):
        if not z.cuda_libraries("npps")["npps"]["bindings"]:
            self.skipTest("requires NPP")
        stream = z.cuda.Stream()
        x = z.Tensor([2, 4, 6], "float32").cuda()
        out = x.copy()
        with z.cuda.stream(stream):
            z.div(x, 2, out=out)
        graph = z.cuda.CUDAGraph()
        with z.cuda.graph(graph, stream=stream):
            z.div(x, 2, out=out)
        x.fill_(8)
        with z.cuda.stream(z.cuda.Stream()):
            graph.replay()
        self.assertEqual(out.tolist(), [4, 4, 4])
