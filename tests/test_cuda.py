"""Optional CUDA integration tests with CPU tensors as the reference."""

import math
import unittest

import arvon


@unittest.skipUnless(arvon.cuda_available(), "CUDA runtime, GPU and cuBLAS required")
class CudaMatmulTests(unittest.TestCase):
    def check_matmul(self, a, b):
        expected = a @ b
        actual = arvon.matmul(a.to("cuda"), b.to(device="cuda"), backend="cuda")
        self.assertEqual(actual.device, "cuda:0")
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.tolist(), expected.tolist())

    def test_device_mismatch_before_execution(self):
        host = arvon.Tensor([[1, 2], [3, 4]], "float32")
        gpu = host.to("cuda")
        for fn in (lambda: host + gpu, lambda: gpu + host, lambda: gpu @ host,
                   lambda: arvon.add(gpu, gpu, out=host), lambda: gpu.neg(out=host),
                   lambda: gpu.sum(dim=0, out=host[0]), lambda: gpu.sum(backend="cpu")):
            with self.assertRaisesRegex(ValueError, "to[(]device[)]"):
                fn()
        self.assertEqual(host.tolist(), [[1, 2], [3, 4]])
        self.assertEqual(gpu.tolist(), host.tolist())

    def test_precision_and_strided_batches(self):
        for dtype in ("float16", "bfloat16", "float32", "float64"):
            with self.subTest(dtype=dtype):
                a = arvon.Tensor(range(24), dtype).reshape(2, 3, 4)
                self.check_matmul(a, a.transpose(-2, -1))

    def test_vector_and_broadcast(self):
        a = arvon.Tensor(range(24), "float32").reshape(2, 3, 4)
        v = arvon.Tensor([1, -1, 2, -2], "float32")
        self.check_matmul(v, v[::-1])
        self.check_matmul(a, v)
        self.check_matmul(v, a.transpose(-1, -2))
        self.check_matmul(a[:, None, ::-1], a.transpose(-1, -2)[None])

    def test_empty_and_aliased_output(self):
        empty = arvon.Tensor([], "float32").reshape(2, 3, 0)
        self.check_matmul(empty, empty.transpose(1, 2))
        self.check_matmul(empty.transpose(1, 2), empty)
        a = arvon.Tensor([[1, 2], [3, 4]], "float64")
        expected = a @ a
        a = a.to("cuda")
        out = a.T
        self.assertIs(arvon.matmul(a, a, backend="cuda", out=out), out)
        self.assertEqual(out.tolist(), expected.tolist())

    def test_unsupported_dtype(self):
        a = arvon.Tensor([1, 2]).to("cuda")
        with self.assertRaises(TypeError):
            arvon.matmul(a, a, backend="cuda")



@unittest.skipUnless(
    arvon.cuda_available() and all(
        lib["bindings"] for lib in arvon.cuda_libraries("cudnn", "cutensor", "npps").values()
    ),
    "requires CUDA, cuDNN, cuTENSOR and NPP",
)
class CudaTensorTests(unittest.TestCase):
    def check_tensor(self, actual, expected):
        self.assertEqual(actual.device, "cuda:0")
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        for x, y in zip(actual.reshape(-1).tolist(), expected.reshape(-1).tolist(), strict=True):
            self.assertTrue(math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-7), (x, y))

    def test_mixed_matmul(self):
        a = arvon.Tensor(range(24), "float32").reshape(2, 3, 4)
        b = arvon.Tensor(range(8), "float64").reshape(4, 2)
        expected = a[:, ::-1] @ b
        self.check_tensor(a.cuda()[:, ::-1] @ b.cuda(), expected)
        self.check_tensor(arvon.matmul(a.to("cuda")[:, ::-1], b.to("cuda"), backend="cuda"), expected)

    def test_elementwise(self):
        for dtype in ("float16", "bfloat16", "float32", "float64"):
            a = arvon.Tensor([[1, 2, 3], [4, 5, 6]], dtype)
            b = arvon.Tensor([[-2], [3]], dtype)
            for op in (arvon.neg, arvon.abs, arvon.sqrt, arvon.exp, arvon.log):
                with self.subTest(dtype=dtype, op=op):
                    x = b if op == arvon.abs else a
                    self.check_tensor(op(x.cuda().T), op(x.T))
                    self.check_tensor(op(x.to("cuda").T, backend="cuda"), op(x.T))
            for op in (arvon.add, arvon.sub, arvon.mul, arvon.div, arvon.floor_divide):
                with self.subTest(dtype=dtype, op=op):
                    expected = op(a[:, ::-1], b)
                    self.check_tensor(op(a.cuda()[:, ::-1], b.cuda()), expected)
                    self.check_tensor(op(a.to("cuda")[:, ::-1], b.to("cuda"), backend="cuda"), expected)

    def test_broadcast_operands_in_both_orders(self):
        a = arvon.Tensor(range(48), "float32").reshape(2, 3, 2, 4)
        for shape in ((4,), (3, 1, 1), (2, 1, 2, 1), (1, 3, 1, 4), (1,)):
            b = arvon.Tensor(range(math.prod(shape)), "float64").reshape(shape)
            for op in (arvon.add, arvon.sub, arvon.mul):
                with self.subTest(shape=shape, op=op):
                    x, y = a.cuda(), b.cuda()[::-1]
                    self.check_tensor(op(x, y), op(a, b[::-1]))
                    self.check_tensor(op(y, x), op(b[::-1], a))
        self.check_tensor(a.cuda()[:1] - a.cuda()[:, :1], a[:1] - a[:, :1])

    def test_reductions(self):
        for dtype in ("float16", "bfloat16", "float32", "float64"):
            a = arvon.Tensor(range(24), dtype).reshape(2, 3, 4)
            x, y = a[:, ::-1, 1:], a.cuda()[:, ::-1, 1:]
            for op in (arvon.sum, arvon.sum_squares, arvon.min, arvon.max, arvon.mean):
                with self.subTest(dtype=dtype, op=op):
                    expected_scalar = op(x)
                    self.assertIsInstance(expected_scalar, arvon.Tensor)
                    self.assertEqual(expected_scalar.shape, ())
                    self.assertEqual(expected_scalar.item(), op(x, dim=(0, 1, 2)).item())
                    for result in (op(y), op(y, dim=None, backend="cuda")):
                        self.assertIsInstance(result, arvon.Tensor)
                        self.assertEqual(result.shape, ())
                        self.assertEqual(result.dtype, dtype)
                        self.assertEqual(result.device, y.device)
                        self.assertEqual(result.item(), expected_scalar.item())
                        self.assertEqual(result.mean().item(), expected_scalar.item())
                    expected = op(x, dim=(0, 2), keepdim=True)
                    self.check_tensor(op(y, dim=(0, 2), keepdim=True), expected)
                    self.check_tensor(op(y, dim=(0, 2), keepdim=True, backend="cuda"), expected)
            self.assertEqual(y.sum(dim=1).device, y.device)

    def test_full_reduction_stays_on_device(self):
        x = arvon.Tensor([[1, 2], [3, 4]], "float32", device="cuda")
        total = x.sum()
        self.assertEqual((x - total).tolist(), [[-9, -8], [-7, -6]])
        self.assertEqual(total.mean().device, x.device)
        self.assertEqual(total.mean().item(), 10)
        self.assertEqual(x.sum(keepdim=True).shape, (1, 1))
        self.assertIs(x.mean(out=total), total)
        self.assertEqual(total.item(), 2.5)

    def test_scalars_promotion_and_writeback(self):
        a = arvon.Tensor([[1, 2], [3, 4]], "float32")
        x = a.cuda()
        self.check_tensor(2 - x, 2 - a)
        self.check_tensor(x / 2, a / 2)
        b = arvon.Tensor([0.5, 1.5], "float64")
        self.check_tensor(x + b.cuda(), a + b)
        x += b.cuda()
        a += b
        self.check_tensor(x, a)
        out = x.T
        expected = a + a
        self.assertIs(arvon.add(x, x, out=out), out)
        self.check_tensor(out, expected)
        target = x[:, 0]
        self.assertIs(x.sum(dim=1, out=target), target)
        self.check_tensor(target, expected.T.sum(dim=1))
        with self.assertRaises(TypeError):
            arvon.Tensor([1, 2], "int64").cuda().neg()

    def test_division_checks_before_writing(self):
        for dtype in ("float32", "float64"):
            zero = abs(arvon.Tensor([-0.0], dtype).cuda()).item()
            self.assertEqual(math.copysign(1, zero), 1)
            for values in ([-0.0], [float("nan"), 0.0], [1.0, -0.0]):
                y = arvon.Tensor(values, dtype).cuda()
                x = arvon.Tensor([7] * len(values), dtype).cuda()
                for op in (arvon.div, arvon.floor_divide):
                    with self.assertRaises(ZeroDivisionError):
                        op(x, y, out=x)
                    self.assertEqual(x.tolist(), [7] * len(values))
            y = arvon.Tensor([float("nan"), 1], dtype).cuda()
            self.assertTrue(math.isnan((1 / y)[0]))
            self.assertTrue(math.isnan(y.max().item()))

    def test_empty_and_high_rank(self):
        x = arvon.Tensor([], "float32").reshape(3, 0).cuda()
        self.assertEqual((x + 1).shape, x.shape)
        self.assertEqual(x.sum(dim=1).tolist(), [0, 0, 0])
        self.assertEqual(x.sum_squares().item(), 0)
        with self.assertRaises(ValueError):
            x.mean()
        a = arvon.Tensor(range(8), "float32").reshape(2, 1, 1, 1, 1, 2, 1, 1, 2)
        self.check_tensor(a.cuda().sum((0, 8)), a.sum((0, 8)))
