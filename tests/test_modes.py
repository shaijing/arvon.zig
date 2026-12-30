"""Dispatch modes shared by module functions, methods and numeric slots."""

import unittest
from array import array

import arvon
from arvon import Tensor


class DispatchModeTests(unittest.TestCase):
    def test_backend_requests(self):
        x = Tensor([1, 2], "float32")
        for key in (None, "auto", "cpu"):
            with self.subTest(backend=key):
                self.assertEqual(arvon.neg(x, backend=key).tolist(), [-1, -2])
                self.assertEqual(arvon.explain("neg", x, backend=key)["backend"], "cpu")
                result = arvon.eval_shape(lambda t, key=key: t.neg(backend=key), x)
                self.assertEqual(result, arvon.AbstractValue(x.shape, x.dtype))
        for key in ("backend", "cpu:0", "cuda:0", "metal:1", "cpu\0junk"):
            with self.subTest(backend=key), self.assertRaisesRegex(ValueError, "expected auto"):
                x.neg(backend=key)
        for key in ("cuda", "metal"):
            with self.subTest(backend=key), self.assertRaisesRegex(TypeError, "tracing"):
                arvon.eval_shape(lambda t, key=key: t.neg(backend=key), x)
        with self.assertRaisesRegex(ValueError, "meta does not select kernels"):
            arvon.explain("neg", x, backend="meta")
        for key in ("auto", "meta"):
            with self.assertRaises(ValueError), arvon.autocast(device=key):
                pass

    def test_meta_only_infers(self):
        x = Tensor([[1], [2]], "float32")
        y = Tensor([1, 2, 3], "float32")
        self.assertEqual(arvon.add(x, y, backend="meta"),
                         {"shape": (2, 3), "dtype": "float32"})
        self.assertEqual(x.div(0, backend="meta")["shape"], x.shape)
        self.assertEqual(x.sum(backend="meta")["shape"], ())
        with self.assertRaises(ValueError):
            x.matmul(y, backend="meta")
        with self.assertRaises(TypeError):
            x.neg(out=x, backend="meta")
        for key in ("invalid", "metal", "cuda"):
            with self.assertRaises(ValueError):
                x.neg(backend=key)
        self.assertEqual(x.tolist(), [[1], [2]])

    def test_autocast_context(self):
        x = Tensor([[1, 2]], "float32")
        with arvon.autocast("bf16"):
            self.assertEqual((x @ x.T).dtype, "bfloat16")
            self.assertEqual(x.matmul(x.T, backend="meta")["dtype"], "bfloat16")
            out = Tensor([[0]], "bfloat16")
            self.assertIs(arvon.matmul(x, x.T, out=out), out)
            self.assertEqual(out.tolist(), [[5]])
            with arvon.autocast(None):
                self.assertEqual((x @ x.T).dtype, "float32")
            with self.assertRaisesRegex(RuntimeError, "exit"), arvon.autocast("float16"):
                self.assertEqual((x @ x.T).dtype, "float16")
                raise RuntimeError("exit")
            self.assertEqual((x @ x.T).dtype, "bfloat16")
            self.assertEqual((x + x).dtype, "float32")
        self.assertEqual((x @ x.T).dtype, "float32")
        with self.assertRaises(ValueError), arvon.autocast("int32"):
            pass

    def test_tensor_has_no_gradient_api(self):
        with self.assertRaises(TypeError):
            Tensor([1.0], requires_grad=True)
        x = Tensor([1.0])
        for name in ("grad", "requires_grad", "requires_grad_", "backward", "zero_grad", "detach"):
            self.assertFalse(hasattr(x, name))
        for name in ("grad", "value_and_grad", "jvp", "vjp", "linearize"):
            self.assertFalse(hasattr(arvon._native, name))
            self.assertTrue(callable(getattr(arvon, name)))
        for name in ("jet", "trans", "linear_transpose", "traceable"):
            self.assertFalse(hasattr(arvon, name))
        self.assertIsInstance((x * x).sum().item(), float)

    def test_cuda_never_moves_host_inputs(self):
        x = Tensor([[1, 2], [3, 4]], "float32")
        groups = (
            (("neg", "abs", "sqrt", "exp", "log"), (x,)),
            (("sum", "sum_squares", "mean", "min", "max"), (x,)),
            (("add", "sub", "mul", "div", "floor_divide", "matmul"), (x, x)),
        )
        for names, args in groups:
            for name in names:
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "to[(]device[)]"):
                        getattr(arvon, name)(*args, backend="cuda")
                    with self.assertRaises(ValueError):
                        arvon.explain(name, *args, backend="cuda")
        with arvon.autocast("float16"), self.assertRaises(ValueError):
            x.matmul(x, backend="cuda")
        with self.assertRaises(ValueError):
            x.add(2, out=x, backend="cuda")
        self.assertEqual(x.tolist(), [[1, 2], [3, 4]])

    def test_full_reductions_return_typed_scalar_tensors(self):
        x = Tensor([1, 2, 3], "float32")
        for name, expected in (("sum", 6), ("sum_squares", 14), ("mean", 2), ("min", 1), ("max", 3)):
            with self.subTest(name=name):
                for result in (getattr(x, name)(), getattr(arvon, name)(x)):
                    self.assertIsInstance(result, Tensor)
                    self.assertEqual((result.shape, result.dtype, result.device), ((), "float32", "cpu"))
                    self.assertEqual(result.item(), expected)
                    self.assertEqual((result + 1).item(), expected + 1)
        self.assertEqual(Tensor([16777216, 1], "float32").sum().item(), 16777216)
        self.assertEqual(Tensor(3).sum().shape, ())
        self.assertEqual(arvon.sum(array("i", [2, 3])).shape, ())

    def test_buffer_reduction(self):
        x = array("i", [2, 3])
        out = arvon.sum(x, dim=0)
        self.assertEqual(out.shape, ())
        self.assertIs(arvon.sum_squares(x, out=out), out)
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
