"""Device-aware storage, lifetime and native transfer integration."""

import gc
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
        for name in ["", "bad", "cuda:-1", "cuda:", "cuda:0:0", "cpu\0junk"]:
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
        with self.assertRaises(RuntimeError):
            z.Tensor([1.0], requires_grad=True).to("cuda")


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
            for op in (lambda: x @ x, lambda: z.explain("matmul", x, x)):
                with self.assertRaisesRegex(TypeError, "resident autocast"):
                    op()
        with self.assertRaises(BufferError):
            memoryview(x)
        with self.assertRaises(BufferError):
            z.Tensor.from_buffer(x)
        with self.assertRaises(RuntimeError):
            x.requires_grad_()
        with self.assertRaises((ValueError, TypeError)):
            x @ x.cpu()
        with self.assertRaises((ValueError, TypeError)):
            z.matmul(x, x, out=x.cpu())
        with self.assertRaises((ValueError, TypeError)):
            z.matmul(x, x, backend="cpu")
        if self.target.startswith("metal"):
            with self.assertRaises((ValueError, TypeError)):
                x + x
        elif z.cuda_libraries("cudnn")["cudnn"]["bindings"]:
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
