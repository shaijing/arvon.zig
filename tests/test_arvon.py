import gc
import math
import operator
import sysconfig
import unittest
import weakref
from array import array
from importlib.machinery import ExtensionFileLoader

import arvon

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None


class ExtensionTests(unittest.TestCase):
    def test_native(self):
        self.assertIsInstance(arvon._native.__loader__, ExtensionFileLoader)
        self.assertTrue(arvon._native.__file__.endswith(sysconfig.get_config_var("EXT_SUFFIX")))
        self.assertIs(arvon.Tensor, arvon._native.Tensor)
        self.assertEqual(arvon.Tensor.__name__, "Tensor")
        self.assertEqual(arvon.Tensor.__module__, "arvon")
        self.assertEqual(repr(arvon.Tensor([1, 2])[::-1]), "arvon.Tensor([2, 1])")
        self.assertIs(arvon.sum, arvon._native.sum)
        self.assertIs(arvon.sum_squares, arvon._native.sum_squares)

    def test_reductions(self):
        for data in [[], [-3, 4], list(range(-1000, 1000))]:
            values = array("q", data)
            self.assertEqual(arvon.sum(values).item(), sum(data))
            self.assertEqual(arvon.sum_squares(values).item(), sum(x*x for x in data))
            values.append(0)  # Resizing requires that the export was released.
        raw = bytearray(17)
        view = memoryview(raw)[1:].cast("q")
        view[0], view[1] = 3, -2
        self.assertEqual(arvon.sum(view.toreadonly()).item(), 1)

    def test_buffer_errors(self):
        for fn in [arvon.sum, arvon.sum_squares]:
            with self.assertRaises(TypeError):
                fn([])
            self.assertEqual(fn(memoryview(array("q", range(4)))[::2]).item(), fn(array("q", [0, 2])).item())
            self.assertEqual(fn(memoryview(bytearray(32)).cast("q", shape=[2, 2])).item(), 0)

    def test_reduction_overflow(self):
        maximum = 2**63 - 1
        self.assertEqual(arvon.sum(array("q", [maximum, 1, -1])).item(), maximum)
        for fn, data in [(arvon.sum, [maximum, 1]),
                         (arvon.sum, [-2**63, -1]),
                         (arvon.sum_squares, [maximum]),
                         (arvon.sum_squares, [2**31, 2**31])]:
            values = array("q", data)
            with self.assertRaises(OverflowError):
                fn(values)
            values.append(0)


DTYPES = {
    "bool": "?", "int8": "b", "int16": "h", "int32": "i", "int64": "q",
    "uint8": "B", "uint16": "H", "uint32": "I", "uint64": "Q",
    "float16": "e", "float32": "f", "float64": "d", "complex64": "Zf", "complex128": "Zd",
}


class DTypeTests(unittest.TestCase):
    def test_inference_and_cast(self):
        Tensor = arvon.Tensor
        for values, dtype in [
            ([], "int64"), ([True, False], "bool"), ([True, 1], "int64"),
            ([1, 0.25], "float64"), (iter([1.5, 2]), "float64"),
            (array("f", [0.5]), "float32"),
        ]:
            self.assertEqual(Tensor(values).dtype, dtype)
        a = Tensor([1.5, -2.9, 3], dtype="float32")
        self.assertEqual(a[::-1].astype(int).tolist(), [3, -2, 1])
        self.assertEqual(Tensor(a, dtype=bool).tolist(), [True] * 3)
        self.assertEqual(a.astype(float).dtype, "float64")
        self.assertEqual(Tensor(dtype="uint16").dtype, "uint16")
        for bad in ["bad", "complex32", object()]:
            with self.assertRaises(TypeError):
                Tensor([1], dtype=bad)
        with self.assertRaises(TypeError):
            Tensor([1], "int8", dtype="uint16")

    def test_layout(self):
        import struct
        for dtype, fmt in DTYPES.items():
            with self.subTest(dtype=dtype):
                width = struct.calcsize(fmt.replace("Z", "2"))
                a = arvon.Tensor([0, 1, 0, 1], dtype)
                self.assertEqual(a.dtype, dtype)
                self.assertEqual((a.itemsize, a.nbytes), (width, 4 * width))
                self.assertEqual(memoryview(a).format, fmt)
                b = a[::-2]
                self.assertEqual((b.strides, b.offset), ((-2 * width,), 3 * width))
                self.assertEqual(b.copy().dtype, dtype)
                self.assertEqual(b.copy().tolist(), [1, 1])
                self.assertEqual(b.sum_squares().item(), 2)
                self.assertEqual(b.sum().item(), 2)
                self.assertEqual(b.mean().item(), 1.0)
                self.assertEqual((a.min().item(), a.max().item()), (0, 1))
                self.assertEqual(arvon.sum_squares(a).item(), 2)
                self.assertEqual(arvon.Tensor.from_buffer(memoryview(a)).dtype, dtype)
                self.assertEqual(arvon.Tensor([], dtype).sum().item(), 0)

    def test_float16(self):
        a = arvon.Tensor([1.0001, 65504, 2**-24, -0.0], "float16")
        self.assertEqual(a.tolist(), [1.0, 65504.0, 2**-24, 0.0])
        self.assertEqual(math.copysign(1, a[-1]), -1.0)
        self.assertEqual(a.nbytes, 8)
        self.assertEqual(a[::2].strides, (4,))
        self.assertEqual((a + 0.5).dtype, "float16")
        self.assertEqual((a + 1j).dtype, "complex64")
        self.assertEqual(a.astype("float32").tolist(), a.tolist())
        self.assertEqual(arvon.Tensor([65504, 65504], "float16").sum().item(), math.inf)
        self.assertTrue(math.isinf(arvon.Tensor([1e6], "float16")[0]))

    def test_complex_math(self):
        Tensor = arvon.Tensor
        self.assertEqual(Tensor([1, 2.0, 3j]).dtype, "complex128")
        self.assertEqual(Tensor([1], dtype=complex).dtype, "complex128")
        for dtype in ["complex64", "complex128"]:
            a = Tensor([1+2j, 2-3j, 3], dtype)
            self.assertIsInstance(a[0], complex)
            self.assertEqual(a.conj().tolist(), [1-2j, 2+3j, 3])
            self.assertEqual(a.conjugate().tolist(), a.conj().tolist())
            self.assertEqual((a * a.conj()).tolist(), [5, 13, 9])
            self.assertEqual((a + 0.5).dtype, dtype)
            self.assertEqual((a / 1j).tolist(), [2-1j, -3-2j, -3j])
            self.assertEqual((2j - a).tolist(), [-1, -2+5j, -3+2j])
            self.assertAlmostEqual((1 / a)[1], 1 / (2-3j), places=6)
            self.assertEqual(a[::-1].sum().item(), 6-1j)
            self.assertEqual(a.sum_squares().item(), 1-8j)
            self.assertEqual(arvon.sum_squares(a).item(), 1-8j)
            self.assertAlmostEqual(a.mean().item(), (6-1j)/3)
            b = Tensor([1-3j, 1+2j, 1-5j], dtype)
            self.assertEqual((b.min().item(), b.max().item()), (1-5j, 1+2j))
            with self.assertRaises(TypeError):
                a // 2
            with self.assertRaises(ZeroDivisionError):
                a / 0j
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(a.astype("float32").tolist(), [1, 2, 3])
            self.assertEqual(Tensor([0j, 1j], dtype).astype(bool).tolist(), [False, True])

    def test_component_views(self):
        for dtype, component in [("complex64", "float32"), ("complex128", "float64")]:
            a = arvon.Tensor([1+2j, 3+4j, 5+6j], dtype)
            v = a[::-1].imag
            self.assertIs(v.base, a)
            self.assertEqual(v.dtype, component)
            self.assertEqual(v.offset, a.itemsize * 2 + v.itemsize)
            self.assertEqual(v.strides, (-a.itemsize,))
            self.assertEqual(a.real.tolist(), [1, 3, 5])
            del a
            self.assertEqual(v.tolist(), [6, 4, 2])
            self.assertEqual(v.sum().item(), 12)
            self.assertEqual(v.copy().tolist(), v.tolist())
            self.assertEqual(arvon.Tensor([], dtype).imag.tolist(), [])

    def test_scalar_and_promotion(self):
        a = arvon.Tensor([1, 2], "int16")
        b = arvon.Tensor([2, 3], "float32")
        self.assertEqual((a + b).dtype, "float32")
        self.assertEqual((a + 1).dtype, "int16")
        self.assertEqual((a * 1.25).dtype, "float64")
        self.assertEqual((b + 0.5).dtype, "float32")
        self.assertEqual((a / 2).tolist(), [0.5, 1])
        self.assertEqual((3 / a).tolist(), [3, 1.5])
        self.assertEqual((a + a.astype("uint16")).dtype, "int32")
        self.assertEqual((b + a.astype("int32")).dtype, "float64")
        self.assertEqual((a + a.astype("uint64")).dtype, "float64")
        self.assertEqual((b / 0.0).tolist(), [math.inf, math.inf])
        self.assertEqual(arvon.sum(a).item(), 3)
        self.assertEqual(arvon.sum(array("d", [1.5])).item(), 1.5)

    def test_checked_integers(self):
        for bits in [8, 16, 32, 64]:
            for signed in [False, True]:
                dtype = ("int" if signed else "uint") + str(bits)
                lo = -(2**(bits-1)) if signed else 0
                hi = 2**(bits-int(signed)) - 1
                a = arvon.Tensor([lo, hi], dtype)
                self.assertEqual(a.tolist(), [lo, hi])
                for value in [lo - 1, hi + 1]:
                    with self.assertRaises(OverflowError):
                        arvon.Tensor([value], dtype)
                with self.assertRaises(OverflowError):
                    a + 1
                with self.assertRaises(OverflowError):
                    a - 1
        self.assertEqual(arvon.Tensor([250, 250], "uint8").sum().item(), 500)
        with self.assertRaises(OverflowError):
            arvon.Tensor([256]).astype("uint8")
        with self.assertRaises(OverflowError):
            arvon.Tensor([2**64 - 1, 1], "uint64").sum()
        with self.assertRaises(OverflowError):
            arvon.Tensor([2**32], "uint64").sum_squares()

    def test_signed_index_conversion(self):
        class NegativeOne:
            def __index__(self):
                return -1

        class BadIndex:
            def __index__(self):
                raise ValueError("invalid index")

        self.assertEqual(arvon.Tensor(NegativeOne(), "int64").item(), -1)
        with self.assertRaisesRegex(ValueError, "invalid index"):
            arvon.Tensor(BadIndex(), "int64")

    def test_float_values(self):
        a = arvon.Tensor([0.5, 1.25], "float32")
        self.assertIsInstance(a[0], float)
        self.assertEqual(a.sum_squares().item(), 1.8125)
        for value in [math.nan, math.inf, -math.inf]:
            with self.assertRaises(OverflowError):
                arvon.Tensor([value]).astype("int32")
        b = arvon.Tensor([2.0, math.nan])
        self.assertTrue(math.isnan(b.min().item()) and math.isnan(b.max().item()))

    def test_bool(self):
        a = arvon.Tensor([True, False])
        self.assertIs(a[0], True)
        self.assertEqual((a + a[::-1]).tolist(), [True, True])
        self.assertEqual((a * a[::-1]).tolist(), [False, False])
        with self.assertRaises(TypeError):
            a - a


class BFloat16Tests(unittest.TestCase):
    def test_rounding_and_range(self):
        midpoint = 1 + 2**-8
        a = arvon.Tensor([1, midpoint, midpoint + 2**-52, 1 + 3 * 2**-8, -0.0], "bf16")
        self.assertEqual((a.dtype, a.itemsize, a.nbytes), ("bfloat16", 2, 10))
        self.assertEqual(a.bf16_bits().tolist(), [0x3f80, 0x3f80, 0x3f81, 0x3f82, 0x8000])
        self.assertEqual(a.tolist(), [1, 1, 1 + 2**-7, 1 + 2**-6, -0.0])
        self.assertEqual(math.copysign(1, a[-1]), -1)
        limits = arvon.Tensor([2**-134, 2**-133, 2**-126, 1e30, 1e39, -math.inf, math.nan], "bfloat16")
        self.assertEqual(limits.bf16_bits()[:3].tolist(), [0, 1, 128])
        self.assertTrue(math.isfinite(limits[3]))
        self.assertEqual(limits[4:6].tolist(), [math.inf, -math.inf])
        self.assertTrue(math.isnan(limits[6]))
        self.assertEqual(arvon.Tensor([2**63 + 2**55 + 1], "bf16").bf16_bits()[0], 0x5f01)

    def test_ops_and_reductions(self):
        a = arvon.Tensor([1.5, -2.0, 4.0], "bfloat16")
        self.assertEqual((a + 0.5).dtype, "bfloat16")
        self.assertEqual((a - 1).tolist(), [0.5, -3.0, 3.0])
        self.assertEqual((a * a[::-1]).tolist(), [6, 4, 6])
        self.assertEqual((6 / a).tolist(), [4, -3, 1.5])
        self.assertEqual((a // 1.5).tolist(), [1, -2, 2])
        self.assertEqual((a.min().item(), a.max().item(), a.sum().item()), (-2, 4, 3.5))
        self.assertEqual(a.mean().item(), 1.1640625)
        self.assertEqual(a.sum_squares().item(), 22.25)
        self.assertEqual(arvon.sum_squares(a[::-1]).item(), 22.25)
        self.assertEqual(arvon.Tensor([256, 1, -256], "bf16").sum().item(), 1)
        self.assertEqual(arvon.Tensor(dtype="bf16").sum().item(), 0.0)
        self.assertTrue(math.isnan(arvon.Tensor([1, math.nan], "bf16").max().item()))
        self.assertEqual((a / 0).tolist(), [math.inf, -math.inf, math.inf])

    def test_cast_and_promotion(self):
        a = arvon.Tensor([1.5, 2], "bf16")
        for dtype, result in [
            ("bool", "bfloat16"), ("int8", "bfloat16"), ("uint16", "float32"),
            ("int32", "float64"), ("float16", "float32"), ("float32", "float32"),
            ("float64", "float64"), ("complex64", "complex64"), ("complex128", "complex128"),
        ]:
            other = arvon.Tensor([1, 1], dtype)
            self.assertEqual((a + other).dtype, result)
            self.assertEqual((other + a).tolist(), [2.5, 3])
        self.assertEqual((a + 1j).dtype, "complex64")
        self.assertEqual(a.astype("int8").tolist(), [1, 2])
        self.assertEqual(a.astype("float16").astype("bf16").tolist(), a.tolist())
        self.assertEqual(a.astype("float32").tolist(), a.tolist())
        with self.assertRaises(OverflowError):
            arvon.Tensor([math.inf], "bf16").astype("int64")

    def test_raw_views(self):
        raw = array("H", [0x3f80, 0x7f81, 0x8000])
        a = arvon.Tensor.from_bf16_bits(raw)
        self.assertEqual(a[0], 1)
        self.assertTrue(math.isnan(a[1]))
        self.assertEqual(a.copy().bf16_bits().tolist(), list(raw))
        self.assertEqual(a[::-1].bf16_bits().tolist(), list(reversed(raw)))
        view = memoryview(a.bf16_bits())
        self.assertFalse(view.readonly)
        raw[0] = 0x4000
        self.assertEqual(a[0], 2)
        with self.assertRaises(BufferError):
            memoryview(a)
        with self.assertRaises(TypeError):
            arvon.Tensor.from_bf16_bits(array("h", [0]))
        with self.assertRaises(TypeError):
            arvon.Tensor([1]).bf16_bits()
        del a
        with self.assertRaises(BufferError):
            raw.append(0)
        view.release()
        raw.append(0)


class TensorTests(unittest.TestCase):
    def test_constructor(self):
        for data in [[1, 2], (1, 2), range(1, 3), iter([1, 2]), array("q", [1, 2]),
                     memoryview(array("q", [1, 0, 2]))[::2], arvon.Tensor([1, 2])]:
            a = arvon.Tensor(data)
            self.assertEqual(a.tolist(), [1, 2])
            self.assertEqual(list(a), [1, 2])
            self.assertEqual(len(a), 2)
            self.assertEqual(repr(a), "arvon.Tensor([1, 2])")
        for source in [[1, 2], array("q", [1, 2])]:
            a = arvon.Tensor(source)
            source[0] = 100
            self.assertEqual(a[0], 1)

    def test_invalid_input(self):
        for value in [None, [object()], ["3"], iter([1, None])]:
            with self.assertRaises(TypeError):
                arvon.Tensor(value)
        with self.assertRaises(OverflowError):
            arvon.Tensor([2**63])
        with self.assertRaises(TypeError):
            arvon.Tensor(data=[1])

        def broken():
            yield 1
            raise RuntimeError("iterator failed")

        with self.assertRaisesRegex(RuntimeError, "iterator failed"):
            arvon.Tensor(broken())

    def test_indexing(self):
        a = arvon.Tensor(range(6))
        self.assertEqual(a[-1], 5)
        self.assertEqual(a[::-2].tolist(), [5, 3, 1])
        self.assertEqual(a[1:-1].tolist(), [1, 2, 3, 4])
        for i in [6, -7, 2**100]:
            with self.assertRaises(IndexError):
                a[i]
        with self.assertRaises(ValueError):
            a[::0]
        a[0] = 42
        self.assertEqual(a[0], 42)

    def test_buffer_lifetime(self):
        view = memoryview(arvon.Tensor([-1, 0, 1]))
        self.assertFalse(view.readonly)
        self.assertEqual(view.format, "q")
        self.assertEqual(view.shape, (3,))
        self.assertEqual(view.strides, (8,))
        self.assertEqual(view.tolist(), [-1, 0, 1])
        self.assertEqual(arvon.sum_squares(view).item(), 2)
        self.assertEqual(arvon.sum(view.obj).item(), 0)
        view[0] = 9
        self.assertEqual(view.obj[0], 9)

    def test_ops(self):
        a, b = arvon.Tensor([3, -5]), arvon.Tensor([2, 2])
        self.assertEqual((a + b).tolist(), [5, -3])
        self.assertEqual((a - b).tolist(), [1, -7])
        self.assertEqual((a * b).tolist(), [6, -10])
        self.assertEqual((a // b).tolist(), [1, -3])
        self.assertEqual((10 - a).tolist(), [7, 15])
        self.assertEqual((5 // a).tolist(), [1, -1])
        self.assertEqual((2 * a + 1).tolist(), [7, -9])
        self.assertEqual(a.tolist(), [3, -5])

    def test_op_errors(self):
        a = arvon.Tensor([1, 0])
        with self.assertRaises(ValueError):
            a + arvon.Tensor([1, 2, 3])
        with self.assertRaises(TypeError):
            a * object()
        with self.assertRaises(ZeroDivisionError):
            10 // a
        with self.assertRaises(OverflowError):
            arvon.Tensor([2**63 - 1]) + 1
        with self.assertRaises(OverflowError):
            arvon.Tensor([-2**63]) // -1

    def test_stats(self):
        a = arvon.Tensor([-4, 2, 5])
        self.assertEqual((a.min().item(), a.max().item(), a.sum().item(), a.mean().item()), (-4, 5, 3, 1.0))
        self.assertEqual(a.sum_squares().item(), 45)
        large = arvon.Tensor([2**62, 2**62])
        self.assertEqual(large.mean().item(), float(2**62))
        with self.assertRaises(OverflowError):
            large.sum()
        empty = arvon.Tensor()
        self.assertEqual(empty.sum().item(), 0)
        self.assertEqual(memoryview(empty).tolist(), [])
        for method in [empty.min, empty.max, empty.mean]:
            with self.assertRaises(ValueError):
                method()


class MultiDimensionalTests(unittest.TestCase):
    def test_constructor_and_indexing(self):
        a = arvon.Tensor([[1, 2.5, 3], (4, 5, 6)])
        self.assertEqual((a.dtype, a.shape, a.strides), ("float64", (2, 3), (24, 8)))
        self.assertEqual((len(a), a.ndim, a.dim(), a.numel(), a.nbytes), (2, 2, 2, 6, 48))
        self.assertEqual((a.size(), a.size(-1), a.stride(), a.stride(0)), ((2, 3), 3, (3, 1), 3))
        self.assertEqual(a[0, -2], 2.5)
        self.assertIs(a[1].base, a)
        self.assertEqual([row.tolist() for row in a], a.tolist())
        self.assertEqual(a[None, ..., 1, None].shape, (1, 2, 1))
        self.assertEqual(a[::-1, ::-2].tolist(), [[6, 4], [3, 1]])
        self.assertEqual(memoryview(a.T).tolist(), a.T.tolist())
        self.assertEqual(a[:, :0].tolist(), [[], []])
        self.assertEqual(arvon.Tensor([[], []]).shape, (2, 0))
        self.assertEqual(arvon.Tensor(range(2) for _ in range(3)).shape, (3, 2))
        for bad in [[[1, 2], [3]], [[1], 2], [[], [[]]], [1, [2]]]:
            with self.assertRaises(ValueError):
                arvon.Tensor(bad)
        for key in [(0, 1, 1), (1, 3), (Ellipsis, Ellipsis)]:
            with self.assertRaises(IndexError):
                a[key]

    def test_scalar(self):
        a = arvon.Tensor(4)
        self.assertEqual((a.shape, a.stride(), a.numel(), a.item()), ((), (), 1, 4))
        self.assertEqual(a.tolist(), 4)
        self.assertEqual(memoryview(a).ndim, 0)
        a[()] = 6
        self.assertEqual(a[()], 6)
        self.assertEqual(a.unsqueeze(0).tolist(), [6])
        self.assertEqual(a.flatten().shape, (1,))
        self.assertEqual((a + 2).shape, ())
        with self.assertRaises(TypeError):
            len(a)
        with self.assertRaises(IndexError):
            a[0]
        with self.assertRaises(ValueError):
            arvon.Tensor([1, 2]).item()

    def test_layout_transforms(self):
        root = arvon.Tensor(range(24))
        a = root.view(2, -1, 4)
        self.assertEqual(a.shape, (2, 3, 4))
        self.assertTrue(a.is_contiguous())
        self.assertIs(a.contiguous(), a)
        v = a.transpose(-2, -1)
        self.assertIs(v.base, root)
        self.assertEqual(v.shape, (2, 4, 3))
        self.assertEqual(v.stride(), (12, 1, 4))
        self.assertEqual(v.tolist(), a.permute((0, -1, 1)).tolist())
        self.assertEqual(v.flatten(1).shape, (2, 12))
        self.assertFalse(v.is_contiguous())
        self.assertTrue(v.contiguous().is_contiguous())
        with self.assertRaises(ValueError):
            v.view(-1)
        c = v.reshape(-1)
        self.assertEqual(c.tolist(), [a[i, k, j] for i in range(2) for j in range(4) for k in range(3)])
        c[0] = 100
        self.assertEqual(a[0, 0, 0], 0)
        a[:, :, ::2].view(-1)[1] = 101
        self.assertEqual(root[2], 101)
        self.assertEqual(a.unsqueeze(0).unsqueeze(-1).squeeze().shape, a.shape)
        self.assertEqual(a.unsqueeze(0).squeeze(dim=1).shape, (1, 2, 3, 4))
        self.assertEqual(a.view("uint8").shape, (2, 3, 32))
        self.assertEqual(a.view("uint8").view("int64").tolist(), a.tolist())
        for bad in [(2, 13), (-1, -1), (-2,), (1,) * 33, (2**62, 8)]:
            with self.assertRaises(ValueError):
                a.reshape(bad)
        with self.assertRaises(ValueError):
            a.permute(0, 1, 1)
        with self.assertRaises(IndexError):
            a.transpose(0, 3)
        with self.assertRaises(ValueError):
            arvon.Tensor([]).reshape(0, -1)

    def test_broadcast_and_write(self):
        a = arvon.Tensor([[1], [2]])
        b = arvon.Tensor([3, 4, 5])
        self.assertEqual((a + b).tolist(), [[4, 5, 6], [5, 6, 7]])
        self.assertEqual((b - a).tolist(), [[2, 3, 4], [1, 2, 3]])
        v = a.expand(-1, 3)
        self.assertEqual(v.strides, (8, 0))
        self.assertFalse(v.writable)
        with self.assertRaises(ValueError):
            v.fill_(0)
        with self.assertRaises(ValueError):
            a += b
        t = arvon.Tensor(range(12)).reshape(2, 2, 3)
        t[:, 1] = b
        t[..., 0] += 1
        self.assertEqual(t[:, 1].tolist(), [[4, 4, 5], [4, 4, 5]])
        t.copy_(a)
        self.assertEqual(t[0].tolist(), [[1] * 3, [2] * 3])
        t[:, :, 1:] = [[7, 8], [9, 10]]
        self.assertEqual(t[1].tolist(), [[1, 7, 8], [2, 9, 10]])
        t += t[:, :, :1]
        self.assertEqual(t[1].tolist(), [[2, 8, 9], [4, 11, 12]])
        x = arvon.Tensor([[1, 2], [3, 4]])
        x[:] = x.T
        self.assertEqual(x.tolist(), [[1, 3], [2, 4]])
        self.assertEqual((arvon.Tensor([[], []]) + a).shape, (2, 0))

    def test_reductions(self):
        t = arvon.Tensor(range(24), "int16").reshape(2, 3, 4)
        self.assertEqual(t.sum().item(), 276)
        self.assertEqual(t.sum(dim=0).dtype, "int64")
        self.assertEqual(t.sum(-1).tolist(), [[6, 22, 38], [54, 70, 86]])
        self.assertEqual(t[..., ::-1].mean((0, 2), keepdim=True).tolist(), [[[7.5], [11.5], [15.5]]])
        self.assertEqual(t.T.max(1).tolist(), [[8, 20], [9, 21], [10, 22], [11, 23]])
        self.assertEqual(t.sum_squares((0, 1, 2)).item(), sum(i*i for i in range(24)))
        self.assertEqual(t.min(keepdim=True).shape, (1, 1, 1))
        self.assertEqual(arvon.Tensor([[], []]).sum(1).tolist(), [0, 0])
        with self.assertRaises(ValueError):
            t.sum((0, -3))
        with self.assertRaises(IndexError):
            t.mean(dim=3)

    def test_matmul(self):
        a = arvon.Tensor([[1, 2, 3], [4, 5, 6]])
        b = arvon.Tensor([1, 2, 3])
        self.assertEqual((b @ b).item(), 14)
        self.assertEqual((a @ b).tolist(), [14, 32])
        self.assertEqual((b @ a.T).tolist(), [14, 32])
        self.assertEqual(a.matmul(a.T).tolist(), [[14, 32], [32, 77]])
        self.assertEqual((a.expand(3, 2, 3) @ a.T).shape, (3, 2, 2))
        empty = arvon.Tensor([[], []])
        self.assertEqual((empty @ empty.T).tolist(), [[0, 0], [0, 0]])
        with self.assertRaises(ValueError):
            a @ a
        with self.assertRaises(OverflowError):
            arvon.Tensor([127], "int8") @ arvon.Tensor([2], "int8")

    def test_torch(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("install PyTorch for multidimensional DLPack tests")
        x = torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 4).transpose(1, 2)
        t = arvon.Tensor.from_dlpack(x)
        self.assertEqual(t.stride(), x.stride())
        self.assertEqual(t.tolist(), x.tolist())
        self.assertEqual((t @ t.transpose(-1, -2)).tolist(), (x @ x.transpose(-1, -2)).tolist())
        self.assertEqual(t.mean(1).tolist(), x.mean(1).tolist())
        out = torch.from_dlpack(t)
        self.assertEqual(out.shape, x.shape)
        if t.writable:
            self.assertEqual(out.data_ptr(), x.data_ptr())
            t[:, 1, 0] = -1
            self.assertEqual(x[1, 1, 0].item(), -1)


class MutationTests(unittest.TestCase):
    def test_permissions(self):
        a = arvon.Tensor([1, 2, 3])
        b = a[::-1]
        r = a.readonly()
        self.assertTrue(a.writable and b.writeable)
        self.assertIs(r.base, a)
        a.setflags(write=False)
        self.assertTrue(b.writable)
        b[1] = 9
        self.assertEqual(r[1], 9)
        locked = a[:]
        a.writable = True
        for view in [locked, r, r[1:], r.view("uint8"), arvon.Tensor.from_buffer(b"12")]:
            self.assertFalse(view.writable)
            self.assertTrue(memoryview(view).readonly)
            with self.assertRaises(ValueError):
                view.writeable = True
            with self.assertRaises(ValueError):
                view[0] = 1
            with self.assertRaises(ValueError):
                view += 1
            for method, args in [(view.zero_, ()), (view.fill_, (3,)), (view.copy_, (b,))]:
                with self.assertRaises(ValueError):
                    method(*args)
            self.assertTrue(view.copy().writable)
        self.assertEqual(a.tolist(), [1, 9, 3])
        with self.assertRaises(TypeError):
            a.writable = 1

    def test_slices_and_broadcast(self):
        a = arvon.Tensor(range(8))
        a[-1] = -1
        a[6::-2] = range(4)
        a[1:6:2] = 8
        self.assertEqual(a.tolist(), [3, 8, 2, 8, 1, 8, 0, -1])
        a[::-2] = [4]
        a[::2] = arvon.Tensor([5])
        self.assertEqual(a.tolist(), [5, 4] * 4)
        a[:0] = []
        a[::2] += 3
        self.assertEqual(a.tolist(), [8, 4] * 4)
        with self.assertRaises(TypeError):
            del a[1:]
        with self.assertRaises(ValueError):
            a[:] = [1, 2]
        with self.assertRaises(IndexError):
            a[-9] = 0
        with self.assertRaises(ValueError):
            a[::0] = 0
        self.assertEqual(a.tolist(), [8, 4] * 4)

    def test_aliasing(self):
        a = arvon.Tensor(range(6))
        a[1:] = a[:-1]
        self.assertEqual(a.tolist(), [0, 0, 1, 2, 3, 4])
        a[:] = a[::-1]
        self.assertEqual(a.tolist(), [4, 3, 2, 1, 0, 0])
        a.add_(a[::-1])
        self.assertEqual(a.tolist(), [4, 3, 3, 3, 3, 4])
        raw = array("q", range(6))
        left = arvon.Tensor.from_buffer(raw)
        right = arvon.Tensor.from_buffer(raw)
        left[::-1] = right
        self.assertEqual(list(raw), [5, 4, 3, 2, 1, 0])
        left[1:] += right[:-1]
        self.assertEqual(list(raw), [5, 9, 7, 5, 3, 1])
        left[:] = left[1:2]
        self.assertEqual(list(raw), [9] * 6)

    def test_dtypes_and_identity(self):
        for dtype in [*DTYPES, "bfloat16"]:
            with self.subTest(dtype=dtype):
                a = arvon.Tensor([0, 1, 0], dtype)
                b = a[::-1]
                self.assertIs(b.fill_(1), b)
                self.assertIs(b.zero_(), b)
                self.assertIs(b.copy_([1, 0, 1]), b)
                self.assertIs(b.add_(b), b)
                self.assertIs(b.mul_(b), b)
                self.assertEqual(a.tolist(), [1, 0, 1] if dtype == "bool" else [4, 0, 4])
                self.assertEqual(a.dtype, dtype)
        a = arvon.Tensor([1.5, 3], "float32")
        alias = a
        a += 2
        a *= 2
        a -= 1
        a /= 2
        a //= 2
        self.assertIs(a, alias)
        self.assertEqual(a.tolist(), [1, 2])
        self.assertIs(a.div_(2).sub_(0).floor_div_(0.5), a)
        self.assertEqual(a.tolist(), [1, 2])
        a += arvon.Tensor([0.5, 1.5], "float64")
        self.assertEqual(a.dtype, "float32")
        self.assertEqual(a.tolist(), [1.5, 3.5])

    def test_errors_are_atomic(self):
        a = arvon.Tensor([2, 127], "int8")
        for op, value, error in [
            (operator.iadd, 1, OverflowError),
            (operator.imul, 2, OverflowError),
            (operator.ifloordiv, arvon.Tensor([2, 0], "int8"), ZeroDivisionError),
            (operator.itruediv, 2, TypeError),
            (operator.iadd, 1.5, TypeError),
            (operator.iadd, arvon.Tensor([2, 1], "int16"), OverflowError),
            (operator.iadd, arvon.Tensor([2, 3, 4]), ValueError),
        ]:
            with self.assertRaises(error):
                op(a, value)
            self.assertEqual(a.tolist(), [2, 127])
        for value in [[0, 128], arvon.Tensor([0, 128]), 256]:
            with self.assertRaises(OverflowError):
                a[:] = value
            self.assertEqual(a.tolist(), [2, 127])
        b = arvon.Tensor([1.0, 2.0])
        b /= arvon.Tensor([3.0, 0.0])
        self.assertEqual(b.tolist(), [1 / 3, math.inf])

    def test_unaligned_and_reinterpreted(self):
        raw = bytearray(9)
        a = arvon.Tensor.from_buffer(raw, "float32", offset=1)
        a[:] = [1.5, 2]
        a *= 2
        self.assertEqual(a.tolist(), [3, 4])
        self.assertEqual(raw[1:], array("f", [3, 4]).tobytes())
        b = arvon.Tensor([1, 2], "bf16")
        b.view("uint16")[0] = 0x4040
        self.assertEqual(b[0], 3)
        arvon.Tensor.from_buffer(b, "uint16")[1] = 0x4080
        self.assertEqual(b[1], 4)
        z = arvon.Tensor([1+2j, 3+4j], "complex64")
        z.real[::-1].copy_([5, 6])
        z.imag.mul_(2)
        self.assertEqual(z.tolist(), [6+4j, 5+8j])
        self.assertFalse(z.readonly().imag.writable)
        z.real += 1
        z.imag = z.real[::-1]
        self.assertEqual(z.tolist(), [7+6j, 6+7j])
        self.assertFalse(a.imag.writable)

    def test_permission_change_in_callback(self):
        a = arvon.Tensor([1, 2])

        class Lock:
            def __index__(self):
                a.writable = False
                return 5

        with self.assertRaises(ValueError):
            a.fill_(Lock())
        self.assertEqual(a.tolist(), [1, 2])


class TensorViewTests(unittest.TestCase):
    def test_layout(self):
        a = arvon.Tensor(range(10))
        b = a[1::2][::-1]
        self.assertIsNone(a.base)
        self.assertIs(b.base, a)
        self.assertEqual((b.ndim, b.dtype, b.itemsize), (1, "int64", 8))
        self.assertEqual((b.shape, b.strides, b.offset, b.nbytes), ((5,), (-16,), 72, 40))
        self.assertEqual(b.tolist(), [9, 7, 5, 3, 1])
        self.assertEqual(memoryview(b).strides, (-16,))
        self.assertEqual(memoryview(b).tolist(), b.tolist())
        self.assertFalse(memoryview(b).c_contiguous)
        self.assertEqual(b[-1], 1)
        with self.assertRaises(AttributeError):
            b.offset = 0

    def test_strided_math(self):
        a = arvon.Tensor(range(10))[::-2]
        b = a[::-1]
        self.assertEqual((a + b).tolist(), [10] * 5)
        self.assertEqual((2 * a - 1).tolist(), [17, 13, 9, 5, 1])
        self.assertEqual((20 // b).tolist(), [20, 6, 4, 2, 2])
        self.assertEqual((a.sum().item(), a.sum_squares().item()), (25, 165))
        self.assertEqual((a.min().item(), a.max().item(), a.mean().item()), (1, 9, 5.0))
        self.assertEqual((arvon.sum(a).item(), arvon.sum_squares(a).item()), (25, 165))
        with self.assertRaises(OverflowError):
            arvon.Tensor([2**63 - 1, 0, 1])[::2].sum()

    def test_copy_and_pin(self):
        source = array("q", range(8))
        a = arvon.Tensor.from_buffer(source)
        b = a[::-1][1::2]
        self.assertIs(a.base, source)
        snapshots = [b.copy(), arvon.Tensor(b), b + 0]
        del a
        source[6] = -6
        self.assertEqual(b[0], -6)
        for snapshot in snapshots:
            self.assertIsNone(snapshot.base)
            self.assertEqual(snapshot.strides, (8,))
            self.assertEqual(snapshot.tolist(), [6, 4, 2, 0])
        exported = memoryview(b)
        del b
        with self.assertRaises(BufferError):
            source.append(1)
        self.assertEqual(exported.tolist(), [-6, 4, 2, 0])
        exported.release()
        source.append(1)

    def test_degenerate_views(self):
        a = arvon.Tensor(range(6))
        for step in [2**100, -2**100]:
            b = a[::step][::-1]
            self.assertEqual(b.tolist(), list(range(6))[::step][::-1])
        for b in [a[4:2], a[1:1:-1][::-1], arvon.Tensor()[::-1]]:
            self.assertEqual(memoryview(b).tolist(), [])
            self.assertEqual(b.sum().item(), 0)
            self.assertEqual(b.copy().tolist(), [])

    def test_cycle_through_slice(self):
        class Owner(array):
            pass

        data = Owner("q", range(5))
        ref = weakref.ref(data)
        data.view = arvon.Tensor.from_buffer(data)[::-1]
        del data
        gc.collect()
        self.assertIsNone(ref())


class InteropTests(unittest.TestCase):
    def test_view_reinterprets_bits(self):
        source = array("H", [0x3F80, 0x4000, 0x7FC1])
        raw = arvon.Tensor.from_buffer(source)
        a = raw[::-1].view(dtype="bf16")
        self.assertIs(a.base, raw)
        self.assertEqual(a.strides, (-2,))
        self.assertTrue(math.isnan(a[0]))
        self.assertEqual(a.view("uint16").tolist(), list(reversed(source)))
        source[0] = 0x4040
        self.assertEqual(a[-1], 3.0)
        self.assertEqual(a[-1:].astype("uint16")[0], 3)
        with self.assertRaises(ValueError):
            a.view("uint8")

    def test_view_resize(self):
        a = arvon.Tensor([1, 2, 3], "uint32")
        b = a[1:].view("uint8")
        self.assertEqual((b.offset, b.strides, b.shape), (4, (1,), (8,)))
        self.assertEqual(b.view("uint32").tolist(), [2, 3])
        self.assertEqual(b[:0].view("complex128").shape, (0,))
        with self.assertRaises(ValueError):
            b[1:].view("uint16")

    def test_raw_range_and_pin(self):
        raw = bytearray(b"x" + array("H", [0x3F80, 0x4000]).tobytes() + b"y")
        a = arvon.Tensor.from_buffer(raw, dtype="bf16", offset=1, count=2)
        self.assertEqual(a.tolist(), [1, 2])
        self.assertEqual(a.offset, 1)
        self.assertEqual(arvon.Tensor.from_buffer(a, "uint16")[1], 0x4000)
        raw[1:3] = array("H", [0x4040]).tobytes()
        self.assertEqual(a[0], 3)
        with self.assertRaises(BufferError):
            raw.append(0)
        del a
        raw.append(0)
        for count, offset in [(-2, 0), (1, -1), (0, 8), (4, 0), (-1, 0)]:
            with self.assertRaises(ValueError):
                arvon.Tensor.from_buffer(raw, "bf16", count=count, offset=offset)
        raw.append(0)
        with self.assertRaises(BufferError):
            arvon.Tensor.from_buffer(memoryview(raw)[::2], "bf16")

    def test_dlpack_capsule_ownership(self):
        raw = array("H", [0x7FC1, 0x4000])
        a = arvon.Tensor.from_buffer(raw, "bf16")
        self.assertEqual(a.__dlpack_device__(), (1, 0))
        unused = a.__dlpack__(max_version=(1, 0), copy=False)
        del unused
        snapshot = arvon.Tensor.from_dlpack(a.__dlpack__(copy=True))
        capsule = a.__dlpack__(max_version=(1, 0), copy=False)
        b = arvon.Tensor.from_dlpack(capsule)[::-1]
        with self.assertRaises(BufferError):
            arvon.Tensor.from_dlpack(capsule)
        del a, capsule
        gc.collect()
        raw[1] = 0x4040
        self.assertEqual(snapshot[1], 2)
        self.assertEqual(b.view("uint16").tolist(), [0x4040, 0x7FC1])
        with self.assertRaises(BufferError):
            raw.append(0)
        del b
        raw.append(0)

    def test_dlpack_legacy_and_errors(self):
        class Legacy:
            def __dlpack__(self):
                return arvon.Tensor([1, 2]).__dlpack__()

        self.assertEqual(arvon.Tensor.from_dlpack(Legacy()).tolist(), [1, 2])
        a = arvon.Tensor([]).readonly()
        self.assertEqual(arvon.Tensor.from_dlpack(a.__dlpack__()).tolist(), [])
        for kwargs in [{"copy": False}, {"stream": 1}, {"dl_device": (2, 0)}]:
            with self.assertRaises(BufferError):
                a.__dlpack__(**kwargs)
        with self.assertRaises(TypeError):
            a.__dlpack__(max_version=1)

    def test_torch_bfloat16(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("install PyTorch for BF16 DLPack tests")
        t = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
        a = arvon.Tensor.from_dlpack(t[::2])
        t[0] = 4
        self.assertEqual(a.tolist(), [4, 3])
        out = torch.from_dlpack(a)
        self.assertEqual(out.dtype, torch.bfloat16)
        if a.writable:
            self.assertEqual(out.data_ptr(), t.data_ptr())
            out[0] = 9
            self.assertEqual(a[0], 9)
            a[0] = 4
            self.assertEqual(t[0].item(), 4)
        snapshot = torch.from_dlpack(a.readonly())
        snapshot[0] = 9
        self.assertEqual(a[0], 4)
        del t
        gc.collect()
        self.assertEqual(a.sum().item(), 7)


class BorrowTests(unittest.TestCase):
    def test_pin_until_last_view_released(self):
        data = array("q", [1, 2])
        a = arvon.Tensor.from_buffer(data)
        data[0] = 10
        self.assertEqual(a.tolist(), [10, 2])
        view = memoryview(a)
        del a
        with self.assertRaises(BufferError):
            data.append(3)
        view.release()
        data.append(3)

    def test_cycle(self):
        class Owner(array):
            pass

        owner = Owner("q", [1])
        ref = weakref.ref(owner)
        owner.view = arvon.Tensor.from_buffer(owner)
        del owner
        gc.collect()
        self.assertIsNone(ref())

    def test_no_implicit_copy(self):
        with self.assertRaises(TypeError):
            arvon.Tensor.from_buffer([1, 2])
        wrong = array("d", [1.0])
        view = arvon.Tensor.from_buffer(memoryview(wrong).cast("B").cast("d", shape=[1, 1]))
        self.assertEqual(view.shape, (1, 1))
        del view
        wrong.append(2.0)
        a = arvon.Tensor.from_buffer(array("q"))
        self.assertEqual(a.tolist(), [])
        self.assertEqual(a.sum().item(), 0)


@unittest.skipIf(np is None, "install arvon[numpy] for NumPy interoperability tests")
class NumPyTests(unittest.TestCase):
    def test_multidimensional_layouts(self):
        x = np.arange(120).reshape(2, 3, 4, 5)
        for raw in [x, x.T, x[::-1, :, 1::2, ::-2], x[:0], np.array(3)]:
            for load in [arvon.Tensor, arvon.Tensor.from_buffer, arvon.Tensor.from_dlpack]:
                t = load(raw)
                self.assertEqual(t.shape, raw.shape)
                self.assertEqual(t.tolist(), raw.tolist())
                self.assertEqual(t.copy().shape, raw.shape)
                self.assertEqual(t.astype("float32").shape, raw.shape)
                if raw.size and load != arvon.Tensor:
                    self.assertEqual(t.strides, raw.strides)
                    self.assertTrue(np.shares_memory(raw, np.asarray(t)))
                    self.assertTrue(np.shares_memory(raw, np.from_dlpack(t, copy=False)))
        raw = x[::-1, :, ::-1, ::2]
        t = arvon.Tensor.from_buffer(raw)
        t[1, :, :, 1] += 10
        np.testing.assert_array_equal(raw, t.tolist())
        np.testing.assert_array_equal(t.sum((0, 2)), raw.sum((0, 2)))
        np.testing.assert_array_equal(t @ t.transpose(-1, -2), raw @ raw.swapaxes(-1, -2))
        self.assertEqual(arvon.Tensor.from_buffer(x, dtype="uint8").shape, (x.nbytes,))

    def test_write_through(self):
        raw = np.arange(5, dtype=np.int64)
        a = arvon.Tensor.from_buffer(raw)
        a[::-2] = np.array([11, 12, 13])
        self.assertEqual(raw.tolist(), [13, 1, 12, 3, 11])
        b = np.asarray(a[::-1], copy=False)
        b[0] = 99
        self.assertEqual(a[-1], 99)
        self.assertFalse(np.asarray(a.readonly(), copy=False).flags.writeable)
        raw.flags.writeable = False
        for t in (arvon.Tensor.from_buffer(raw), arvon.Tensor.from_dlpack(raw)):
            self.assertFalse(t.writable)
            with self.assertRaises(ValueError):
                t.fill_(0)
            self.assertFalse(np.asarray(t).flags.writeable)
        self.assertFalse(arvon.Tensor.from_buffer(np.empty(2, dtype=object), "uint8").writable)

    def test_dlpack_write_flags(self):
        a = arvon.Tensor([1, 2])
        shared = arvon.Tensor.from_dlpack(a.__dlpack__(max_version=(1, 0)))
        shared[0] = 8
        self.assertEqual(a[0], 8)
        frozen = a.readonly()
        capsule = frozen.__dlpack__(max_version=(1, 0), copy=False)
        self.assertFalse(arvon.Tensor.from_dlpack(capsule).writable)
        self.assertFalse(np.from_dlpack(frozen, copy=False).flags.writeable)
        broadcast = np.lib.stride_tricks.as_strided(np.arange(1), shape=(4,), strides=(0,))
        self.assertFalse(arvon.Tensor.from_dlpack(broadcast).writable)

    def test_dlpack_sharing(self):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                raw = np.arange(6).astype(dtype)
                a = arvon.Tensor.from_dlpack(raw[::-2])
                self.assertEqual(a.dtype, dtype)
                b = np.from_dlpack(a, copy=False)
                self.assertTrue(np.shares_memory(raw, b))
                self.assertTrue(a.writable)
                self.assertEqual(b.strides, raw[::-2].strides)
                raw[5] = 0
                del a
                self.assertEqual(b.tolist(), raw[::-2].tolist())

    def test_dlpack_numpy_lifetime(self):
        raw = np.arange(6)
        raw.flags.writeable = False
        ref = weakref.ref(raw)
        a = arvon.Tensor.from_dlpack(raw)
        del raw
        self.assertIsNotNone(ref())
        self.assertEqual(a.tolist(), list(range(6)))
        del a
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(arvon.Tensor.from_dlpack(np.zeros((2, 2))).shape, (2, 2))
        self.assertEqual(np.from_dlpack(arvon.Tensor([]), copy=False).size, 0)

    def test_bfloat16_raw_numpy(self):
        raw = np.array([0x3f80, 0x4000, 0x4040], dtype=np.uint16)
        a = arvon.Tensor.from_bf16_bits(raw)
        view = np.asarray(a[::-1].bf16_bits(), copy=False)
        self.assertTrue(np.shares_memory(view, raw))
        self.assertTrue(view.flags.writeable)
        self.assertEqual(view.strides, (-2,))
        self.assertEqual(a.astype("float32").tolist(), [1, 2, 3])
        raw[2] = 0x4080
        self.assertEqual(a[-1], 4)
        self.assertEqual(view[0], 0x4080)
        self.assertEqual(arvon.Tensor.from_buffer(raw).dtype, "uint16")

    def test_numpy_components(self):
        for dtype in [np.complex64, np.complex128]:
            source = np.array([1+2j, -3+4j, 5-6j], dtype=dtype)
            a = arvon.Tensor.from_buffer(source)
            v = np.asarray(a[::-1].imag, copy=False)
            self.assertTrue(np.shares_memory(source, v))
            self.assertTrue(np.shares_memory(source, np.asarray(a.real, copy=False)))
            self.assertTrue(v.flags.writeable)
            source[2] = 1-7j
            self.assertEqual(v[0], -7)
            np.testing.assert_allclose(np.asarray(a / (2+4j)), source / (2+4j))
            np.testing.assert_allclose(np.asarray((3+2j) / a), (3+2j) / source)
            self.assertEqual(a.sum_squares().item(), np.sum(source**2))

    def test_unaligned_complex_and_half_buffers(self):
        for dtype in [np.float16, np.complex64, np.complex128]:
            raw = bytearray(1 + 4 * np.dtype(dtype).itemsize)
            source = np.frombuffer(raw, dtype=dtype, offset=1)
            source[:] = [0.5, -2, 1, 5]
            if dtype != np.float16:
                source.imag[:] = [4, -6, 7, 3]
            a = arvon.Tensor.from_buffer(source)
            self.assertTrue(np.shares_memory(np.asarray(a, copy=False), source))
            self.assertEqual(a[::-1].tolist(), source[::-1].tolist())

    def test_dtype_roundtrips(self):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                source = np.arange(6).astype(dtype)
                a = arvon.Tensor.from_buffer(source)
                view = np.asarray(a[::-2], copy=False)
                self.assertTrue(np.shares_memory(source, view))
                self.assertEqual(view.dtype, source.dtype)
                self.assertEqual(a.dtype, dtype)
                self.assertEqual(arvon.Tensor(source[::-2]).dtype, dtype)
                self.assertEqual(arvon.Tensor(source[::-2]).tolist(), source[::-2].tolist())
                self.assertEqual(arvon.Tensor([1], dtype=source.dtype).dtype, dtype)
                self.assertEqual(a.astype(source.dtype.type).dtype, dtype)
                source[-1] = 0
                self.assertEqual(view[0], 0)
                self.assertEqual(a[-1], 0)

    def test_promotion_matrix(self):
        for left in DTYPES:
            for right in DTYPES:
                a = np.array([1, 2, 3], dtype=left)
                b = np.array([1, 1, 1], dtype=right)
                x, y = arvon.Tensor(a), arvon.Tensor(b)
                for op in [operator.add, operator.sub, operator.mul, operator.floordiv, operator.truediv]:
                    if left == right == "bool" and op is operator.sub:
                        continue
                    if op is operator.floordiv and (left.startswith("complex") or right.startswith("complex")):
                        with self.assertRaises(TypeError):
                            op(x, y)
                        continue
                    with self.subTest(left=left, right=right, op=op):
                        expected = op(a, b)
                        actual = op(x, y)
                        self.assertEqual(actual.dtype, expected.dtype.name)
                        self.assertEqual(actual.tolist(), expected.tolist())

    def test_roundtrip(self):
        source = np.arange(6, dtype=np.int64)[1:5]
        borrowed = arvon.Tensor.from_buffer(source)
        copied = arvon.Tensor(source)
        exported = np.asarray(borrowed, copy=False)
        self.assertTrue(np.shares_memory(source, exported))
        self.assertFalse(np.shares_memory(source, np.asarray(copied, copy=False)))
        self.assertEqual(source.ctypes.data, exported.ctypes.data)
        self.assertTrue(exported.flags.writeable)
        source[0] = -1
        self.assertEqual(borrowed[0], -1)
        self.assertEqual(exported[0], -1)
        self.assertEqual(copied[0], 1)
        self.assertEqual(borrowed.sum().item(), 8)
        self.assertEqual(arvon.sum(source).item(), 8)
        self.assertEqual(arvon.sum_squares(source).item(), 30)
        self.assertEqual((borrowed * 2).tolist(), [-2, 4, 6, 8])
        self.assertEqual(borrowed[::-1].tolist(), [4, 3, 2, -1])

    def test_nested_zero_copy(self):
        source = np.arange(12, dtype=np.int64)
        a = arvon.Tensor.from_buffer(source)
        b = a[2:11:2][::-1]
        result = np.asarray(b, copy=False)
        self.assertTrue(np.shares_memory(result, source))
        self.assertEqual(result.strides, (-16,))
        self.assertEqual(result.ctypes.data, source.ctypes.data + b.offset)
        self.assertTrue(result.flags.writeable)
        self.assertFalse(np.shares_memory(result, np.asarray(b.copy())))
        del a, b
        source[8] = -8
        self.assertEqual(result.tolist(), [10, -8, 6, 4, 2])

    def test_readonly_lifetime(self):
        owner = np.arange(4, dtype=np.int64)
        owner.flags.writeable = False
        ref = weakref.ref(owner)
        exported = np.asarray(arvon.Tensor.from_buffer(owner), copy=False)
        del owner
        gc.collect()
        self.assertIsNotNone(ref())
        self.assertEqual(exported.tolist(), [0, 1, 2, 3])
        del exported
        gc.collect()
        self.assertIsNone(ref())

    def test_empty_and_unaligned(self):
        empty = arvon.Tensor.from_buffer(np.empty(0, dtype=np.int64))
        self.assertEqual(np.asarray(empty, copy=False).shape, (0,))
        source = np.frombuffer(bytearray(17), offset=1, dtype=np.int64)
        a = arvon.Tensor.from_buffer(source)
        source[:] = [3, -5]
        self.assertEqual(a.sum().item(), -2)
        self.assertTrue(np.shares_memory(source, np.asarray(a, copy=False)))

    def test_incompatible(self):
        for dtype in [np.dtype("i8").newbyteorder("S"), np.dtype("c8").newbyteorder("S")]:
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                arvon.Tensor.from_buffer(np.arange(4, dtype=dtype))
        self.assertEqual(arvon.Tensor.from_buffer(np.zeros((2, 3), dtype=np.int64)).shape, (2, 3))
        strided = np.arange(6, dtype=np.int64)[::2]
        self.assertEqual(arvon.Tensor.from_buffer(strided).strides, strided.strides)
        with self.assertRaises(BufferError):
            arvon.Tensor.from_buffer(strided, count=1)
        self.assertEqual(arvon.Tensor(strided).tolist(), [0, 2, 4])


if __name__ == "__main__":
    unittest.main()
