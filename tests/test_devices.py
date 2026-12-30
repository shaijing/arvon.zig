"""Device-aware storage, lifetime and native transfer integration."""

import gc
import math
import sys
import unittest

import arvon as z


class DeviceTests(unittest.TestCase):
    def test_cpu_transfer_and_copy(self):
        x = z.Tensor([[1, 2], [3, 4]], device="cpu")
        self.assertEqual(x.device, "cpu")
        self.assertIs(x.cpu(), x)
        self.assertIs(x.to("cpu"), x)
        self.assertIs(x.to(), x)
        self.assertIs(x.to(device=None), x)
        self.assertIsNot(x.to(copy=True), x)
        copy = x.T.to(device="cpu", copy=True)
        self.assertIsNone(copy.base)
        self.assertEqual(copy.tolist(), [[1, 3], [2, 4]])
        copy[0, 0] = 9
        self.assertEqual(x[0, 0], 1)
        self.assertEqual(memoryview(x.T).strides, x.T.strides)
        self.assertEqual(x.__dlpack_device__(), (1, 0))

    def test_device_validation(self):
        x = z.Tensor([1, 2])
        for name in ["", "bad", "auto", "meta", "cpu:0", "cuda:-1", "cuda:", "cuda:0:0", "cpu\0junk"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                x.to(name)
        with self.assertRaises(TypeError):
            x.to(0)
        with self.assertRaises(ValueError):
            x.cuda(-1)
        with self.assertRaises(RuntimeError):
            x.cuda(2**30)
        if sys.platform != "darwin":
            with self.assertRaises(RuntimeError):
                x.to("metal")


class DeviceChecks:
    def test_transfers_and_shared_views(self):
        x = z.Tensor([[1, 2, 3], [4, 5, 6]], "float32")
        y = x.T.to(self.target)
        self.assertEqual(y.device, self.target)
        self.assertIs(y.to(self.target), y)
        self.assertIs(y.to(), y)
        clone = y.to(copy=True)
        self.assertEqual(clone.device, self.target)
        clone.zero_()
        self.assertEqual(y.to("cpu").tolist(), x.T.tolist())
        self.assertEqual(y.cpu().tolist(), x.T.tolist())
        self.assertEqual(y.__dlpack_device__(), self.code)
        rev = y.T[:, ::-1]
        self.assertIs(rev.base, y)
        self.assertEqual(rev.tolist(), [[3, 2, 1], [6, 5, 4]])
        self.assertEqual(rev[0, 1], 2)
        self.assertEqual(rev.cpu().device, "cpu")
        self.assertEqual(rev[0, 1:2].item(), 2)
        dup = rev.contiguous()
        self.assertTrue(dup.is_contiguous())
        self.assertEqual(dup.device, self.target)
        self.assertEqual(dup.tolist(), rev.tolist())
        self.assertEqual(rev.reshape(6).tolist(), [3, 2, 1, 6, 5, 4])
        del y
        gc.collect()
        rev[0, 1] = 7
        self.assertEqual(rev[0, 1], 7)
        self.assertEqual(dup[0, 1], 2)
        rev.copy_(rev[:, ::-1])
        self.assertEqual(rev.tolist(), [[1, 7, 3], [4, 5, 6]])
        rev[:, :1].fill_(9)
        self.assertEqual(rev.tolist(), [[9, 7, 3], [9, 5, 6]])
        self.assertEqual(rev.zero_().tolist(), [[0] * 3] * 2)
        with self.assertRaises(ValueError):
            rev.readonly().zero_()

    def test_device_operators(self):
        x = z.Tensor([[1, 2], [3, 4]], "float32", device=self.target)
        backend = self.target.split(":")[0]
        self.assertEqual(z.matmul(x, x, backend=backend).device, self.target)
        self.assertEqual(z.explain("matmul", x, x, backend=backend)["backend"], backend)
        self.assertEqual((x @ x).device, self.target)
        self.assertEqual(((x @ x) @ x).tolist(), [[37, 54], [81, 118]])
        self.assertEqual((x.T @ x[:, ::-1]).tolist(), [[14, 10], [20, 14]])
        self.assertEqual(z.matmul(x, x, backend="meta")["shape"], (2, 2))
        self.assertIs(z.matmul(x, x, out=x), x)
        self.assertEqual(x.tolist(), [[7, 10], [15, 22]])
        empty = z.Tensor([], "float32", device=self.target).reshape(3, 0)
        self.assertEqual((empty @ empty.T).tolist(), [[0.0] * 3] * 3)

    def test_planned_writeback(self):
        src = z.Tensor([[1, 2], [3, 4]], "float32", device=self.target)
        data = z.Tensor([[0, 0], [0, 0], [0, 0]], "float32", device=self.target)
        out = data[1:]
        self.assertFalse(z.explain("matmul", src, src, out=out)["staged"])
        self.assertIs(z.matmul(src, src, out=out), out)
        self.assertEqual(data.tolist(), [[0, 0], [7, 10], [15, 22]])
        other = out.T
        self.assertTrue(z.explain("matmul", src, src, out=other)["staged"])
        self.assertIs(z.matmul(src, src, out=other), other)
        self.assertEqual(out.tolist(), [[7, 15], [10, 22]])
        self.assertTrue(z.explain("matmul", src, src, out=src)["staged"])
        self.assertIs(z.matmul(src, src, out=src), src)
        self.assertEqual(src.tolist(), [[7, 10], [15, 22]])

    def test_broadcast_and_overlapping_copy(self):
        dst = z.Tensor(range(15), "int32", device=self.target).reshape(5, 3)
        self.assertIs(dst.fill_(7), dst)
        self.assertEqual(dst.tolist(), [[7] * 3] * 5)
        src = z.Tensor([1, 2, 3], "int32")
        self.assertIs(dst.copy_(src), dst)
        self.assertEqual(dst.tolist(), [[1, 2, 3]] * 5)
        dst.copy_(dst[1, ::-1])
        self.assertEqual(dst.tolist(), [[3, 2, 1]] * 5)

    def test_device_guards(self):
        x = z.Tensor([[1, 2], [3, 4]], "float32", device=self.target)
        with z.autocast("bf16"):
            self.assertEqual((x @ x).dtype, "float32")
            self.assertEqual(z.explain("matmul", x, x)["dtype"], "float32")
        with self.assertRaises(BufferError):
            memoryview(x)
        with self.assertRaises(BufferError):
            z.Tensor.from_buffer(x)
        with self.assertRaises((ValueError, TypeError)):
            x @ x.cpu()
        with self.assertRaises((ValueError, TypeError)):
            z.matmul(x, x, out=x.cpu())
        with self.assertRaises((ValueError, TypeError)):
            z.matmul(x, x, backend="cpu")
        if self.target.startswith("metal") or z.cuda_libraries("cudnn")["cudnn"]["bindings"]:
            self.assertEqual((x + x).tolist(), [[2, 4], [6, 8]])
        else:
            with self.assertRaisesRegex(RuntimeError, "cuDNN"):
                x + x


@unittest.skipUnless(z.cuda_available(), "requires CUDA and cuBLAS")
class CudaStorageTests(DeviceChecks, unittest.TestCase):
    target = "cuda:0"
    code = (2, 0)

    def test_cuda_dlpack(self):
        x = z.Tensor([1.0, 2.0, 3.0]).cuda()
        a = x[::-1].__dlpack__(stream=1, max_version=(1, 0), copy=False)
        y = z.Tensor.from_dlpack(a)
        self.assertEqual(y.device, self.target)
        self.assertEqual(y.tolist(), [3, 2, 1])
        y[1] = 10
        self.assertEqual(x[1], 10)
        with self.assertRaises(BufferError):
            z.Tensor.from_dlpack(a)
        with self.assertRaises(BufferError):
            x.__dlpack__(stream=0)
        with self.assertRaises(BufferError):
            x.__dlpack__(dl_device=(1, 0))
        snapshot = z.Tensor.from_dlpack(x.__dlpack__(copy=True))
        x[2] = 8
        del x
        gc.collect()
        self.assertEqual(snapshot.tolist(), [1, 10, 3])
        self.assertEqual(y.tolist(), [8, 10, 1])
        raw = z.Tensor([1.0, 2.0], "bfloat16").cuda().bf16_bits()
        self.assertEqual(raw.tolist(), [0x3F80, 0x4000])


@unittest.skipUnless(sys.platform == "darwin", "requires macOS and Metal")
class MetalStorageTests(DeviceChecks, unittest.TestCase):
    target = "metal:0"
    code = (8, 0)

    def test_pointwise_broadcast_and_writeback(self):
        for dtype in ("float16", "bfloat16", "float32"):
            a = z.Tensor([[1], [-3], [7]], dtype)
            b = z.Tensor([1, 2, 4], dtype)
            x, y = a.metal()[::-1], b.metal()[::-1]
            for op in (z.add, z.sub, z.mul, z.div, z.floor_divide):
                with self.subTest(dtype=dtype, op=op):
                    result = op(x, y)
                    self.assertEqual(result.device, self.target)
                    self.assertEqual(result.dtype, dtype)
                    self.assertEqual(result.tolist(), op(a[::-1], b[::-1]).tolist())
            self.assertEqual((2 - x).tolist(), (2 - a[::-1]).tolist())
            self.assertEqual((x[:0] + y).shape, (0, 3))
            dst = (x + y).T
            expected = dst.cpu() + dst.cpu().T
            self.assertIs(z.add(dst, dst.T, out=dst), dst)
            self.assertEqual(dst.tolist(), expected.tolist())
            dst *= 2
            self.assertEqual(dst.tolist(), (expected * 2).tolist())

    def test_unary_and_special_values(self):
        a = z.Tensor([0.25, 1, 2, 4], "float32")
        x = a.metal()[::-1]
        for op in (z.neg, z.abs, z.sqrt, z.exp, z.log):
            actual = op(x).tolist()
            for v, ref in zip(actual, op(a[::-1]).tolist(), strict=True):
                self.assertTrue(math.isclose(v, ref, rel_tol=1e-6, abs_tol=1e-7))
        y = z.Tensor([0, 1, -1], "float32").metal() / 0
        self.assertTrue(math.isnan(y[0]))
        self.assertEqual(y[1:].tolist(), [math.inf, -math.inf])
        for op in (z.min, z.max, z.sum):
            self.assertTrue(math.isnan(op(y).item()))

    def test_projected_reductions(self):
        for dtype in ("float16", "bfloat16", "float32"):
            a = z.Tensor(range(24), dtype).reshape(2, 3, 4)
            x = a.metal()[::-1, :, 3:0:-1]
            for op in (z.sum, z.sum_squares, z.mean, z.min, z.max):
                actual = op(x, dim=(0, 2), keepdim=True)
                expected = op(a[::-1, :, 3:0:-1], dim=(0, 2), keepdim=True)
                self.assertEqual(actual.tolist(), expected.tolist())
                self.assertEqual(actual.dtype, dtype)
            self.assertEqual(z.explain("sum", x)["accumulator"], "float32")
            empty = x[:, :, :0]
            self.assertEqual(empty.sum(dim=2).tolist(), [[0] * 3] * 2)
            self.assertEqual(empty.sum_squares().item(), 0)
        large = z.Tensor([1, 2, 3], "float32").metal().expand(513, 3)
        self.assertEqual(large.sum(dim=0).tolist(), [513, 1026, 1539])

    def test_cast_and_mixed_matmul(self):
        a = z.Tensor([[1, 2], [3, 4]], "float32")
        x = a.metal()
        for left in ("float16", "bfloat16", "float32"):
            for right in ("float16", "bfloat16", "float32"):
                lhs = x.T.astype(left)
                rhs = x.astype(right)[:, ::-1]
                self.assertEqual(lhs.device, self.target)
                for op in (z.add, z.matmul):
                    expected = op(a.T.astype(left), a.astype(right)[:, ::-1])
                    actual = op(lhs, rhs)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertEqual(actual.tolist(), expected.tolist())
        self.assertEqual(x.astype("float64").tolist(), a.tolist())

    def test_high_rank_and_offset_output(self):
        shape = (2, 1, 1, 1, 3, 1, 1, 1, 2)
        a = z.Tensor(range(12), "float32").reshape(*shape)
        x = a.metal()[::-1]
        data = z.Tensor([-1] * 14, "float32").metal()
        out = data[1:-1].reshape(*shape)
        self.assertFalse(z.explain("add", x, x, out=out)["staged"])
        self.assertIs(z.add(x, x, out=out), out)
        self.assertEqual(data.tolist(), [-1] + (a[::-1] * 2).reshape(12).tolist() + [-1])
        self.assertEqual(out.sum(dim=(0, 8)).tolist(), (a * 2).sum(dim=(0, 8)).tolist())

    def test_bfloat16_rounding(self):
        host = z.Tensor([1 + 2**-8, 1 + 3 * 2**-8, -0.0, math.inf], "float32")
        actual = host.metal()[::-1].astype("bfloat16")
        self.assertEqual(actual.bf16_bits().tolist(), host[::-1].astype("bfloat16").bf16_bits().tolist())

    def test_autocast_metal(self):
        # Rounding the inputs before cancellation differs from casting the output.
        host = z.Tensor([[1, 1 + 2**-13], [2, 3]], "float32")
        a = host.metal()[:, ::-1]
        b = z.Tensor([[1], [-1]], "float32").metal()
        for dtype in ("float16", "bfloat16"):
            with z.autocast(dtype, device="metal"):
                self.assertEqual((host @ host).dtype, "float32")
                self.assertEqual((a + a).dtype, "float32")
                self.assertEqual((a @ b.astype("float16")).dtype, "float32")
                info = z.explain("matmul", a, b)
                self.assertEqual(info["dtype"], dtype)
                self.assertEqual(info["compute_dtype"], "float32")
                self.assertEqual(info["kernel"], "metal.mps")
                self.assertEqual(z.matmul(a, b, backend="meta")["dtype"], dtype)
                out = z.Tensor([[0], [0]], dtype).metal()
                self.assertIs(z.matmul(a, b, out=out), out)
                self.assertEqual(out.tolist(), [[0], [1]])
                with z.autocast(None):
                    self.assertEqual((a @ b).tolist(), [[2**-13], [1]])
                self.assertEqual((a @ b).dtype, dtype)
            self.assertEqual((a @ b).dtype, "float32")
            self.assertEqual(a.tolist(), host[:, ::-1].tolist())

    def test_integer_arithmetic_and_limits(self):
        for bits in (8, 16, 32, 64):
            for signed in (True, False):
                dtype = ("int" if signed else "uint") + str(bits)
                maximum = (1 << (bits - signed)) - 1
                minimum = -maximum - 1 if signed else 0
                with self.subTest(dtype=dtype):
                    host = z.Tensor([minimum, 0, 1, maximum], dtype)
                    x = host.metal()[::-1]
                    self.assertEqual(z.explain("add", x, x)["kernel"], "metal.compute.add")
                    self.assertEqual((x // 3).tolist(), (host[::-1] // 3).tolist())
                    self.assertEqual((x * 1).tolist(), x.tolist())
                    self.assertEqual((x - x).tolist(), [0] * 4)
                    self.assertEqual((x + 0).tolist(), x.tolist())
                    self.assertEqual((x / 2).tolist(), (host[::-1] / 2).tolist())
                    out = z.Tensor([9] * 4, dtype).metal()
                    for op, v in ((z.add, 1), (z.sub, 1), (z.mul, 2)):
                        with self.assertRaises(OverflowError):
                            op(x, v, out=out)
                        self.assertEqual(out.tolist(), [9] * 4)
                    with self.assertRaises(ZeroDivisionError):
                        z.floor_divide(x, 0, out=out)
                    self.assertEqual(out.tolist(), [9] * 4)
                    with self.assertRaises(OverflowError):
                        x += 1
                    self.assertEqual(x.tolist(), host[::-1].tolist())
                    if signed:
                        for op in (z.neg, z.abs):
                            with self.assertRaises(OverflowError):
                                op(x)
                        with self.assertRaises(OverflowError):
                            x // -1
                        self.assertEqual((-x[:3]).tolist(), [-maximum, -1, 0])
                    else:
                        with self.assertRaises(OverflowError):
                            _ = -x

    def test_complex_arithmetic(self):
        for dtype in ("complex64", "complex128"):
            a = z.Tensor([[1+2j, 3-4j], [2j, -1]], dtype)
            b = z.Tensor([1j, 2-1j], dtype)
            x, y = a.metal().T, b.metal()[::-1]
            for op in (z.add, z.sub, z.mul, z.div, z.matmul):
                actual = op(x, y)
                self.assertEqual(actual.device, self.target)
                self.assertEqual(actual.dtype, dtype)
                for v, ref in zip(actual.reshape(-1).tolist(), op(a.T, b[::-1]).reshape(-1).tolist(), strict=True):
                    self.assertAlmostEqual(v, ref, places=5)
            for op in (z.neg, z.abs, z.sqrt, z.exp, z.log, z.sum, z.sum_squares, z.mean, z.min, z.max):
                self.assertEqual(op(x).tolist(), op(a.T).tolist())
            out = x.copy()
            with self.assertRaises(ZeroDivisionError):
                z.div(x, z.Tensor([1j, 0], dtype).metal(), out=out)
            self.assertEqual(out.tolist(), x.tolist())
            with self.assertRaises(TypeError):
                x // y
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(x.astype("float64").tolist(), [[1, 0], [3, -1]])

    def test_shared_precision_and_promotion(self):
        eps = 2**-45
        a = z.Tensor([[1 + eps, -1], [2, 3]], "float64")
        x = a.metal()
        self.assertEqual(z.explain("add", x, x)["kernel"], "metal.shared.cpu.add")
        self.assertEqual((x - 1)[0, 0], eps)
        self.assertEqual(x[0].sum().item(), eps)
        self.assertEqual((x @ x.T).tolist(), (a @ a.T).tolist())
        self.assertEqual(x.exp().tolist(), a.exp().tolist())
        for dtype in ("int16", "uint32", "int64", "float32", "complex64"):
            b = z.Tensor([3, 4], dtype)
            y = b.metal()
            for op in (z.add, z.mul, z.div, z.matmul):
                result = op(x, y)
                self.assertEqual(result.dtype, op(a, b).dtype)
                self.assertEqual(result.tolist(), op(a, b).tolist())
        ints = z.Tensor([[1, 2], [3, 4]], "int32").metal()
        self.assertEqual((ints @ ints).tolist(), [[7, 10], [15, 22]])
        self.assertEqual(ints.T.sum(dim=0).tolist(), [3, 7])
        self.assertEqual(ints.mean().item(), 2.5)
        self.assertEqual(ints.sum_squares().item(), 30)
        small = ints.astype("int8")
        with self.assertRaises(OverflowError):
            small += z.Tensor([2, 128], "int32").metal()
        self.assertEqual(small.tolist(), ints.tolist())
