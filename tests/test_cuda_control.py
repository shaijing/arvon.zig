"""CUDA device selection, stream ownership, dependencies and graph execution."""

import gc
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor

import arvon as z
from arvon import cuda


class ControlTests(unittest.TestCase):
    def test_device_validation_and_annotations(self):
        self.assertGreaterEqual(cuda.device_count(), 0)
        for invalid in (-1, "cpu", "cuda:-1", "cuda:"):
            with self.assertRaises(ValueError):
                cuda.set_device(invalid)
        with self.assertRaises(TypeError):
            cuda.set_stream(object())
        with self.assertRaises(ValueError), z.autocast(device="unknown"):
            pass
        with cuda.nvtx.range("outer"):
            cuda.nvtx.mark("inner")
        self.assertFalse(cuda.is_current_stream_capturing())
        with self.assertRaises(RuntimeError):
            cuda.CUDAGraph().replay()


@unittest.skipUnless(cuda.is_available(), "requires CUDA")
class CudaTests(unittest.TestCase):
    def test_device_and_memory(self):
        device = cuda.current_device()
        self.assertLess(device, cuda.device_count())
        with cuda.device(f"cuda:{device}"):
            props = cuda.get_device_properties()
            self.assertEqual(cuda.get_device_name(), props.name)
            self.assertEqual(cuda.get_device_capability(), (props.major, props.minor))
            self.assertGreater(props.total_memory, 0)
            self.assertGreater(props.multi_processor_count, 0)
            free, total = cuda.mem_get_info(device)
            self.assertGreaterEqual(free, 0)
            self.assertLessEqual(free, total)
            self.assertEqual(z.Tensor([1]).cuda().device, f"cuda:{device}")
        self.assertEqual(cuda.current_device(), device)
        cuda.reset_peak_memory_stats()
        self.assertEqual(cuda.max_memory_allocated(), cuda.memory_allocated())
        self.assertEqual(cuda.max_memory_reserved(), cuda.memory_reserved())

    def test_selection_ownership_and_thread_isolation(self):
        previous = cuda.current_stream()
        self.addCleanup(cuda.set_stream, previous)
        self.assertEqual(cuda.default_stream().cuda_stream, 0)
        selected = cuda.Stream()
        ref = weakref.ref(selected)
        cuda.set_stream(selected)
        del selected
        gc.collect()
        self.assertIsNotNone(ref())
        self.assertIs(cuda.current_stream(), ref())
        self.assertTrue(cuda.current_stream().cuda_stream)

        def worker(shared):
            # Query an existing resource before initializing CUDA on this thread.
            self.assertTrue(shared.query())
            self.assertIs(cuda.current_stream(), cuda.default_stream())
            with cuda.stream(shared):
                self.assertIs(cuda.current_stream(), shared)
            self.assertIs(cuda.current_stream(), cuda.default_stream())

        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(worker, ref()).result()
        self.assertIs(cuda.current_stream(), ref())
        with self.assertRaises(ArithmeticError), cuda.stream(cuda.Stream()):
            raise ArithmeticError
        self.assertIs(cuda.current_stream(), ref())
        cuda.set_stream(previous)
        gc.collect()
        self.assertIsNone(ref())

    def test_stream_dependencies_and_timing(self):
        first, second = cuda.Stream(), cuda.Stream()
        start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
        with cuda.stream(first):
            x = z.Tensor([[1, 2], [3, 4]], "float32").cuda()
            start.record()
            y = x @ x
            done = first.record_event()
        with cuda.stream(second):
            done.wait()
            result = y @ x
            self.assertIs(second.record_event(end), end)
        first.wait_stream(second)
        first.synchronize()
        self.assertTrue(first.query())
        self.assertTrue(done.query())
        end.synchronize()
        self.assertGreaterEqual(start.elapsed_time(end), 0)
        self.assertEqual(result.cpu().tolist(), [[37, 54], [81, 118]])
        with self.assertRaises(RuntimeError):
            done.elapsed_time(end)

    def test_graph_owns_addresses_and_replays_on_other_streams(self):
        stream = cuda.Stream()
        x = z.Tensor([[1, 2], [3, 4]], "float32").cuda()
        y, out = x.copy(), x.copy()
        with cuda.stream(stream):
            z.matmul(x, y, out=out)
        graph = cuda.CUDAGraph()
        unrelated = z.Tensor([1]).pin_memory()
        with cuda.graph(graph, stream=stream):
            del unrelated
            self.assertTrue(cuda.is_current_stream_capturing())
            z.matmul(x, y, out=out)
        self.assertFalse(cuda.is_current_stream_capturing())
        del y
        gc.collect()
        cuda.empty_cache()
        for n in (2, 3):
            with cuda.stream(cuda.Stream()):
                x.copy_(z.Tensor([[n, 0], [0, n]], "float32").cuda())
                graph.replay()
            self.assertEqual(out.cpu().tolist(), [[n, 2 * n], [3 * n, 4 * n]])
        graph.reset()
        with self.assertRaises(RuntimeError):
            graph.replay()

    def test_graph_rejects_imported_storage(self):
        x = z.Tensor([[2]], "float32").cuda()
        out = x.copy()

        # Passing a Tensor directly shares its owned storage. Wrap the
        # DLPack protocol to exercise the external producer path.
        class Producer:
            __dlpack_device__ = x.__dlpack_device__
            __dlpack__ = x.__dlpack__

        imported = z.Tensor.from_dlpack(Producer())
        imported_out = z.Tensor.from_dlpack(out.__dlpack__(max_version=(1, 0)))
        graph = cuda.CUDAGraph()
        for inputs in ((imported, x, out), (x, x, imported_out)):
            with self.assertRaisesRegex(RuntimeError, "owned CUDA"), cuda.graph(graph):
                z.matmul(inputs[0], inputs[1], out=inputs[2])
            self.assertFalse(cuda.is_current_stream_capturing())

    def test_graph_abort_and_recovery(self):
        graph = cuda.CUDAGraph()
        x = z.Tensor([[1]], "float32").cuda()
        out = x.copy()
        with self.assertRaisesRegex(RuntimeError, "non-default"):
            graph.capture_begin()
        with self.assertRaisesRegex(RuntimeError, "out="), cuda.graph(graph):
            z.matmul(x, x)
        self.assertFalse(cuda.is_current_stream_capturing())
        with self.assertRaisesRegex(RuntimeError, "no CUDA tensor"), cuda.graph(graph):
            pass
        with cuda.stream(cuda.Stream()) as stream:
            z.matmul(x, x, out=out)
            with cuda.graph(graph, stream):
                z.matmul(x, x, out=out)
        graph.replay()
        cuda.synchronize()
        self.assertEqual(out.cpu().item(), 1)
