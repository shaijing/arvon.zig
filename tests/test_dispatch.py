"""Cross-check public operator entry points, output reuse and strided kernels."""

import math
import operator
import unittest
from array import array

import arvon
from arvon import Tensor


class DispatchTests(unittest.TestCase):
    def test_named_signatures(self):
        a = Tensor([[1, 2], [3, 4]], "float32")
        for name, op in arvon.primitives.items():
            if op.kind == "mutation":
                with self.assertRaisesRegex(TypeError, "primitive signature"):
                    arvon.explain(name, a, a)
                continue
            kwargs = {}
            if op.arity == 2:
                kwargs = {"other": a}
            elif op.kind == "reduction":
                kwargs = {"dim": 1, "keepdim": True}
            expected = getattr(a, name)(*kwargs.values())
            for owner, args in ((arvon, {"input": a, **kwargs}), (a, kwargs)):
                with self.subTest(name=name, method=owner is a):
                    call = getattr(owner, name)
                    out = expected.copy()
                    out.zero_()
                    self.assertIs(call(**args, out=out, backend="cpu"), out)
                    self.assertEqual(out.tolist(), expected.tolist())
                    self.assertEqual(call(**args, backend="meta")["shape"], expected.shape)
                    with self.assertRaises(TypeError):
                        call(*args.values(), out)
                    with self.assertRaises(TypeError):
                        call(**args, unknown=True)

    def test_deferred_scalar_conversion(self):
        class Scalar:
            calls = 0

            def __float__(self):
                self.calls += 1
                return 2.5

        x = Tensor([1, 2], "float32").reshape(1, 1, 1, 1, 2)
        value = Scalar()
        self.assertEqual(arvon.sub(value, x, backend="meta")["dtype"], "float32")
        self.assertEqual(value.calls, 0)
        self.assertEqual(arvon.explain("sub", value, x)["shape"], x.shape)
        self.assertEqual(value.calls, 1)
        self.assertEqual(arvon.sub(value, x).flatten().tolist(), [1.5, 0.5])
        self.assertEqual(value.calls, 2)
        self.assertIs(x.add_(value), x)
        self.assertEqual(value.calls, 3)
        self.assertEqual(x.flatten().tolist(), [3.5, 4.5])
        self.assertEqual((x + Tensor(1, "float64")).dtype, "float64")

        small = Tensor([1], "int8")
        self.assertEqual(arvon.add(small, 256, backend="meta")["dtype"], "int8")
        with self.assertRaises(OverflowError):
            arvon.explain("add", small, 256)
        with self.assertRaises(OverflowError):
            small.add_(256)
        self.assertEqual(small.item(), 1)

    def test_scalar_conversion_can_run_python(self):
        x = Tensor([1, 2], "float32")

        class Failing:
            def __float__(self):
                raise RuntimeError("failed conversion")

        class Freeze:
            def __float__(self):
                x.writable = False
                return 2.0

        with self.assertRaisesRegex(RuntimeError, "failed conversion"):
            arvon.add(x, Failing(), out=x)
        with self.assertRaisesRegex(ValueError, "read-only"):
            x.add_(Freeze())
        self.assertEqual(x.tolist(), [1, 2])

    def test_binary_entry_points(self):
        a = Tensor([7, -9, 11], "float32")
        b = Tensor([2, 4, 8], "float32")
        cases = [
            ("add", "add_", operator.add),
            ("sub", "sub_", operator.sub),
            ("mul", "mul_", operator.mul),
            ("div", "div_", operator.truediv),
            ("floor_divide", "floor_div_", operator.floordiv),
        ]
        for name, inplace, op in cases:
            with self.subTest(op=name):
                expected = [op(x, y) for x, y in zip(a, b)]
                self.assertEqual(op(a, b).tolist(), expected)
                self.assertEqual(getattr(arvon, name)(a, b).tolist(), expected)
                result = getattr(a, name)(b)
                self.assertEqual(result.tolist(), expected)
                self.assertEqual(result.dtype, "float32")
                buf = Tensor([0] * 6, "float32")
                out = buf[::-2]
                self.assertIs(getattr(arvon, name)(a, b, out=out), out)
                self.assertEqual(
                    buf.tolist(), [0, expected[2], 0, expected[1], 0, expected[0]]
                )
                out.zero_()
                self.assertIs(getattr(a, name)(b, out=out), out)
                self.assertEqual(out.tolist(), expected)
                alias = a.copy()
                self.assertIs(getattr(alias, inplace)(b), alias)
                self.assertEqual(alias.tolist(), expected)
        self.assertEqual(arvon.sub(5, a).tolist(), [-2, 14, -6])
        self.assertEqual(a.tolist(), [7, -9, 11])

    def test_unary_entry_points(self):
        x = Tensor([[1.0, 4.0], [2.0, 3.0]]).T
        self.assertEqual((-x).tolist(), [[-1.0, -2.0], [-4.0, -3.0]])
        self.assertEqual(abs(-x).tolist(), x.tolist())
        for name, op in [
            ("abs", abs),
            ("neg", operator.neg),
            ("sqrt", math.sqrt),
            ("exp", math.exp),
            ("log", math.log),
        ]:
            with self.subTest(op=name):
                src = -x if name == "abs" else x
                out = Tensor([0.0] * 4).reshape(2, 2).T
                self.assertIs(getattr(arvon, name)(src, out=out), out)
                self.assertEqual(getattr(src, name)().tolist(), out.tolist())
                for value, original in zip(out.flatten(), src.flatten()):
                    self.assertAlmostEqual(value, op(original), places=12)

    def test_output_aliases(self):
        a = Tensor(range(6))
        dst = a[1:]
        self.assertIs(arvon.add(a[:-1], 10, out=dst), dst)
        self.assertEqual(a.tolist(), [0, 10, 11, 12, 13, 14])
        x = Tensor([[1, 2], [3, 4]])
        self.assertIs(arvon.add(x, x[:, :1], out=x), x)
        self.assertEqual(x.tolist(), [[2, 3], [6, 7]])
        self.assertIs(arvon.neg(x.T, out=x), x)
        self.assertEqual(x.tolist(), [[-2, -6], [-3, -7]])
        self.assertIs(arvon.matmul(x, x, out=x), x)
        self.assertEqual(x.tolist(), [[22, 54], [27, 67]])
        row = x[0]
        self.assertIs(arvon.sum(x, dim=0, out=row), row)
        self.assertEqual(x.tolist(), [[49, 121], [27, 67]])

    def test_output_validation(self):
        a = Tensor([2, 4, 6])
        for invalid in [
            a.readonly(),
            a.reshape(1, 3),
            a.astype("float64"),
            a[:1].expand(3),
        ]:
            before = invalid.tolist()
            with self.assertRaises((ValueError, TypeError)):
                arvon.add(a, 1, out=invalid)
            self.assertEqual(invalid.tolist(), before)
        out = Tensor([9, 9, 9])
        with self.assertRaises(ValueError):
            arvon.add(a, Tensor([1, 2]), out=out)
        with self.assertRaises(ZeroDivisionError):
            arvon.floor_divide(a, Tensor([2, 1, 0]), out=out)
        self.assertEqual(out.tolist(), [9, 9, 9])
        data = Tensor([1, 2, 127], "int8")
        with self.assertRaises(OverflowError):
            arvon.add(data, 1, out=data)
        self.assertEqual(data.tolist(), [1, 2, 127])

    def test_reduction_and_matmul(self):
        a = Tensor([[1, 2, 3], [4, 5, 6]])[:, ::-1]
        for name, expected in [
            ("sum", [6, 15]),
            ("sum_squares", [14, 77]),
            ("min", [1, 4]),
            ("max", [3, 6]),
            ("mean", [2.0, 5.0]),
        ]:
            with self.subTest(op=name):
                fn = getattr(arvon, name)
                out = Tensor(expected).zero_().reshape(2, 1)
                self.assertIs(fn(a, dim=-1, keepdim=True, out=out), out)
                self.assertEqual(out.tolist(), [[value] for value in expected])
                self.assertEqual(fn(a).item(), getattr(a, name)().item())
                out.zero_()
                self.assertIs(getattr(a, name)(dim=1, keepdim=True, out=out), out)
                self.assertEqual(out.flatten().tolist(), expected)
        b = Tensor([[1, 2, 3], [4, 5, 6]]).T
        out = Tensor([[0, 0], [0, 0]]).T
        self.assertIs(arvon.matmul(a, b, out=out), out)
        self.assertEqual(out.tolist(), [[10, 28], [28, 73]])
        out.zero_()
        self.assertIs(a.matmul(b, out=out), out)
        self.assertEqual(out.tolist(), [[10, 28], [28, 73]])

    def test_vector_tails_and_unaligned_buffers(self):
        for dtype, width in [("float32", 4), ("float64", 8), ("int32", 4)]:
            for n in [0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 257]:
                with self.subTest(dtype=dtype, n=n):
                    raw = bytearray([255] * (n * width + 2))
                    x = Tensor.from_buffer(raw, dtype, offset=1, count=n)
                    x.copy_(range(n))
                    y = Tensor(range(n, 0, -1), dtype)
                    self.assertIs(arvon.add(x, y, out=x), x)
                    self.assertEqual(x.tolist(), [n] * n)
                    self.assertEqual((raw[0], raw[-1]), (255, 255))

    def test_large_contiguous(self):
        n = 2**20 + 3
        a = Tensor.from_buffer(array("f", [1.5]) * n)
        b = Tensor.from_buffer(array("f", [2.0]) * n)
        b[-1] = -4
        self.assertIs(arvon.mul(a, b, out=a), a)
        self.assertEqual((a[0], a[n // 2], a[-1]), (3, 3, -6))
        self.assertEqual(a.sum().item(), (n - 1) * 3 - 6)
        self.assertEqual(b.sum().item(), (n - 1) * 2 - 4)

    def test_numpy_broadcast(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy unavailable")
        x = (
            np.arange(60, dtype=np.float32)
            .reshape(3, 4, 5)
            .transpose(1, 0, 2)[::-1, :, ::-1]
        )
        y = np.arange(1, 6, dtype=np.float64)
        a, b = Tensor.from_buffer(x), Tensor.from_buffer(y)
        result = np.empty_like(x, dtype=np.float64)
        out = Tensor.from_buffer(result)
        self.assertIs(arvon.div(a, b, out=out), out)
        np.testing.assert_allclose(result, x / y)
        np.testing.assert_allclose(arvon.mean(out, dim=(0, 2)), result.mean(axis=(0, 2)))

    def test_torch_bfloat16(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch unavailable")
        x = torch.arange(60, dtype=torch.bfloat16).reshape(3, 4, 5).transpose(1, 2)
        y = torch.arange(4, dtype=torch.bfloat16)
        a, b = Tensor.from_dlpack(x), Tensor.from_dlpack(y)
        out = a.copy()
        self.assertIs(arvon.add(a, b, out=out), out)
        self.assertEqual(out.dtype, "bfloat16")
        self.assertEqual(out.tolist(), torch.add(x, y).tolist())


if __name__ == "__main__":
    unittest.main()
