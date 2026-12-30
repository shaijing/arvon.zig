"""Library-backed CUDA arithmetic, scalar submission, and cache lifetime."""

import math
import unittest

import arvon as z


@unittest.skipUnless(
    z.cuda_available()
    and all(
        lib["bindings"]
        for lib in z.cuda_libraries("cudnn", "cutensor", "npps").values()
    ),
    "requires CUDA, cuDNN, cuTENSOR and NPP",
)
class CudaNumericTests(unittest.TestCase):
    def test_weak_scalar_arithmetic_without_upload(self):
        for dtype in ("float32", "float64"):
            host = z.Tensor([1, -3, 9, 4], dtype)
            x = host.cuda()
            out = x.copy()
            for op in (z.add, z.sub, z.mul, z.div):
                before = z.cuda_memory_stats()
                self.assertIs(op(x, 2, out=out), out)
                after = z.cuda_memory_stats()
                for key in ("cache_hits", "cache_misses"):
                    self.assertEqual(before[key], after[key])
                self.assertEqual(out.tolist(), op(host, 2).tolist())
            self.assertEqual((2 - x).tolist(), (2 - host).tolist())
            self.assertEqual((x // 2).tolist(), (host // 2).tolist())
            for zero in (0, -0.0):
                for op in (z.div, z.floor_divide):
                    op(x, zero, out=out)
                    self.assertEqual(out.tolist(), op(host, zero).tolist())
            self.assertEqual((x[:0] / 0).shape, (0,))
            z.div(x, z.Tensor(0.0, dtype).cuda(), out=x)
            self.assertEqual(x.tolist(), [math.inf, -math.inf, math.inf, math.inf])

    def test_capture_division_reads_current_divisor(self):
        stream = z.cuda.Stream()
        x = z.Tensor([0., -3., 4.], "float32").cuda()
        y = z.Tensor([1., 2., 2.], "float32").cuda()
        out = x.copy()
        graph = z.cuda.CUDAGraph()
        with z.cuda.stream(stream):
            z.div(x, y, out=out)
            with z.cuda.graph(graph, stream=stream):
                z.div(x, y, out=out)
            y.fill_(0)
            graph.replay()
            result = out.tolist()
            self.assertTrue(math.isnan(result[0]))
            self.assertEqual(result[1:], [-math.inf, math.inf])

    def test_division_reuses_leading_broadcast_periods(self):
        # Both operands repeat with different periods. Their leading axes
        # must reset independently when the tile moves to the next batch.
        a = z.Tensor([4, 8, 12], "float32").cuda().expand(5, 2, 3)
        b = z.Tensor([[1, 2, 4], [4, 4, 2]], "float32").cuda().expand(5, 2, 3)
        expected = [[4, 4, 3], [1, 2, 6]]
        self.assertEqual((a / b).tolist(), [expected] * 5)
        self.assertEqual((a // b).tolist(), [expected] * 5)
        # 1025 rows leave a short final tile with the 1 MiB target.
        x = z.Tensor([2, 6], "float32").cuda().expand(1025, 256, 2)
        y = z.Tensor([2, 1], "float32").cuda()[::-1]
        result = x / y
        self.assertEqual(result.shape, (1025, 256, 2))
        self.assertEqual(result[-1, -1].tolist(), [2, 3])

    def test_two_sided_broadcast_and_plan_reuse(self):
        # Alternate rank, sizes and the broadcast masks. More than sixteen
        # shapes force eviction and recreation on the same library handle.
        for k in list(range(2, 21)) + [2, 20]:
            a = z.Tensor(range(k), "float32").reshape(k, 1).cuda()
            b = z.Tensor([1, 2, 3], "float32").cuda()
            out = z.Tensor(range(k * 3), "float32").reshape(k, 3).cuda()
            before = z.cuda_memory_stats()
            z.sub(a, b, out=out)
            after = z.cuda_memory_stats()
            for key in ("cache_hits", "cache_misses"):
                self.assertEqual(before[key], after[key])
            self.assertEqual(out.tolist(), [[i - j for j in (1, 2, 3)] for i in range(k)])
            self.assertEqual((a * b).tolist(), [[i, 2 * i, 3 * i] for i in range(k)])
            self.assertEqual((b - a).tolist(), (-out).tolist())
            self.assertEqual((out + out).tolist(), (out * 2).tolist())
        z.empty_cache()
        self.assertEqual((a - b).tolist(), out.tolist())
        self.assertEqual(z.add(out, out).tolist(), (out * 2).tolist())

    def test_broadcast_preserves_product_zero_sign(self):
        for dtype in ("float32", "float64"):
            x = z.Tensor([-0.0, 1.0], dtype).cuda()
            y = z.Tensor([[1.0], [-1.0]], dtype).cuda()
            product = (x * y).tolist()
            self.assertEqual(math.copysign(1, product[0][0]), -1)
            self.assertEqual(math.copysign(1, product[1][0]), 1)

    def test_high_rank_and_strided_broadcast(self):
        a = z.Tensor(range(8), "float64").reshape(2, 1, 2, 1, 2)
        b = z.Tensor(range(4), "float64").reshape(1, 2, 1, 2, 1)
        x, y = a.cuda()[::-1], b.cuda()[..., ::-1, :]
        self.assertEqual((x + y).tolist(), (a[::-1] + b[..., ::-1, :]).tolist())
        full = z.Tensor(range(32), "float64").reshape(2, 2, 2, 2, 2)
        self.assertEqual((x - full.cuda()).tolist(), (a[::-1] - full).tolist())

    def test_broadcast_before_widening_and_complex_tiles(self):
        for dtype in ("int8", "uint8", "int16", "int32", "complex64", "complex128"):
            with self.subTest(dtype=dtype):
                a = z.Tensor([[4], [6], [8]], dtype)
                b = z.Tensor([2, 3], dtype)
                x = a.cuda()[::-1].expand(7, 3, 1)
                y = b.cuda().expand(7, 1, 2)
                for op in (z.add, z.sub, z.mul):
                    self.assertEqual(op(x, y).tolist(), [op(a[::-1], b).tolist()] * 7)
        a = z.Tensor([[1], [127]], "int8").cuda()
        b = z.Tensor([0, 1], "int8").cuda()
        dst = z.Tensor([[4, 5], [6, 7]], "int8").cuda()
        with self.assertRaises(OverflowError):
            z.add(a, b, out=dst)
        self.assertEqual(dst.tolist(), [[4, 5], [6, 7]])

    def test_checked_integers(self):
        for dtype, maximum in (
            ("int8", 127), ("uint8", 255), ("int16", 32767), ("int32", 2**31 - 1)
        ):
            host = z.Tensor([[1, 2, 3], [4, 5, 6]], dtype)
            x = host.cuda()
            self.assertEqual((7 - x).tolist(), (7 - host).tolist())
            self.assertEqual((x * 2).tolist(), (host * 2).tolist())
            for op in (z.add, z.mul, z.sub):
                self.assertEqual(op(x, x[0]).tolist(), op(host, host[0]).tolist())
            for op in (z.min, z.max, z.mean, z.sum):
                self.assertEqual(op(x, dim=0).tolist(), op(host, dim=0).tolist())
            if dtype != "int32":
                self.assertEqual(x.sum_squares().item(), host.sum_squares().item())
            edge = z.Tensor([1, maximum], dtype).cuda()
            for op, value in ((z.add, 1), (z.mul, 2)):
                with self.assertRaises(OverflowError):
                    op(edge, value, out=edge)
                self.assertEqual(edge.tolist(), [1, maximum])
            if dtype != "uint8":
                lo = z.Tensor([-maximum - 1], dtype).cuda()
                with self.assertRaises(OverflowError):
                    z.abs(lo)
                with self.assertRaises(OverflowError):
                    z.neg(lo)
        # An arbitrary int32 square cannot be accumulated exactly in FP64.
        with self.assertRaises(TypeError):
            z.Tensor([2**31 - 1], "int32").cuda().sum_squares()

    def test_complex_components_and_axis_reductions(self):
        for dtype in ("complex64", "complex128"):
            a = z.Tensor([[1 + 2j, 2 - 3j], [-2j, 4 + 1j]], dtype)
            b = z.Tensor([2j, 1 - 1j], dtype)
            x, y = a.cuda(), b.cuda()
            for op in (z.add, z.sub, z.mul):
                self.assertEqual(op(x, y).tolist(), op(a, b).tolist())
            self.assertEqual((-x).tolist(), (-a).tolist())
            for op in (z.sum, z.mean, z.sum_squares):
                self.assertEqual(op(x).item(), op(a).item())
                self.assertEqual(op(x.T, dim=1).tolist(), op(a.T, dim=1).tolist())

    def test_warmed_plans_capture_and_replay_after_cache_clear(self):
        stream = z.cuda.Stream()
        x = z.Tensor([1, 2, 3], "float32").cuda()
        y = z.Tensor([[4], [5]], "float32").cuda()
        a, b, c = x.copy(), x.copy(), x.copy()
        out = (x + y).copy()

        def submit():
            z.neg(x, out=a)
            z.div(a, 2, out=b)
            z.add(b, b, out=c)
            z.add(c, y, out=out)

        with z.cuda.stream(stream):
            submit()
        graph = z.cuda.CUDAGraph()
        with z.cuda.graph(graph, stream=stream):
            submit()
        z.empty_cache()
        with z.cuda.stream(z.cuda.Stream()):
            x.fill_(4)
            graph.replay()
        self.assertEqual(out.tolist(), [[0, 0, 0], [1, 1, 1]])
        graph.reset()
