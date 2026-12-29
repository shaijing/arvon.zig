"""Dispatch modes shared by module functions, methods and numeric slots."""

import unittest
from array import array

import zigo
from zigo import Tensor


class DispatchModeTests(unittest.TestCase):
    def test_meta_only_infers(self):
        x = Tensor([[1], [2]], "float32")
        y = Tensor([1, 2, 3], "float32")
        self.assertEqual(zigo.add(x, y, backend="meta"),
                         {"shape": (2, 3), "dtype": "float32"})
        self.assertEqual(x.div(0, backend="meta")["shape"], x.shape)
        self.assertEqual(x.sum(backend="meta")["shape"], ())
        with self.assertRaises(ValueError):
            x.matmul(y, backend="meta")
        with self.assertRaises(TypeError):
            x.neg(out=x, backend="meta")
        for key in ("invalid", "cuda"):
            with self.assertRaises(ValueError):
                x.neg(backend=key)
        self.assertEqual(x.tolist(), [[1], [2]])

    def test_autocast_context(self):
        x = Tensor([[1, 2]], "float32")
        with zigo.autocast("bf16"):
            self.assertEqual((x @ x.T).dtype, "bfloat16")
            self.assertEqual(x.matmul(x.T, backend="meta")["dtype"], "bfloat16")
            out = Tensor([[0]], "bfloat16")
            self.assertIs(zigo.matmul(x, x.T, out=out), out)
            self.assertEqual(out.tolist(), [[5]])
            with zigo.autocast(None):
                self.assertEqual((x @ x.T).dtype, "float32")
            with self.assertRaises(ZeroDivisionError), zigo.autocast("float16"):
                self.assertEqual((x @ x.T).dtype, "float16")
                x.div(0)
            self.assertEqual((x @ x.T).dtype, "bfloat16")
            self.assertEqual((x + x).dtype, "float32")
        self.assertEqual((x @ x.T).dtype, "float32")
        with self.assertRaises(ValueError), zigo.autocast("int32"):
            pass

    def test_autocast_grad(self):
        x = Tensor([1, 2], "float32", requires_grad=True)
        with zigo.autocast():
            loss = x @ x
        loss.backward()
        self.assertEqual(x.grad.dtype, "float32")
        self.assertEqual(x.grad.tolist(), [2, 4])

    @unittest.skipUnless(zigo.cuda_available(), "requires cuBLAS")
    def test_cuda_autocast(self):
        x = Tensor([1, 2], "float32")
        with zigo.autocast("float16"):
            out = x.matmul(x, backend="cuda")
        self.assertEqual(out.dtype, "float16")
        self.assertEqual(out.item(), 5)

    def test_buffer_reduction(self):
        x = array("i", [2, 3])
        out = zigo.sum(x, dim=0)
        self.assertEqual(out.shape, ())
        self.assertIs(zigo.sum_squares(x, out=out), out)
        self.assertEqual(out.item(), 13)

    def test_checked_inplace(self):
        x = Tensor([3, -128], "int8")
        with self.assertRaises(OverflowError):
            x.neg_()
        self.assertEqual(x.tolist(), [3, -128])
        self.assertIs(x.floor_divide_(2), x)
        self.assertIs(x.floor_div_(2), x)
        self.assertEqual(x.tolist(), [0, -32])
        z = Tensor([3 + 4j], "complex64")
        self.assertEqual(abs(z).dtype, "float32")
        self.assertEqual(abs(z).tolist(), [5])

    def test_gradient_for_identical_broadcast_axes(self):
        for permute in (lambda x: x.T, lambda x: x.transpose(1, 0), lambda x: x.permute(1, 0)):
            x = Tensor([[5.0]], requires_grad=True)
            grid = x.expand(2, 2)
            permute(grid)[0, 1].backward()
            self.assertEqual(grid.grad.tolist(), [[0, 0], [1, 0]])
            self.assertEqual(x.grad.item(), 1)
        row = Tensor([1.0, 2.0], requires_grad=True)
        row[::-1][0].backward()
        self.assertEqual(row.grad.tolist(), [0, 1])
