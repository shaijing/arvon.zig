from array import array
from importlib.machinery import ExtensionFileLoader
import gc
import unittest
import weakref

import zigo

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None


class ExtensionTests(unittest.TestCase):
    def test_native(self):
        self.assertIsInstance(zigo._native.__loader__, ExtensionFileLoader)
        self.assertIs(zigo.Array, zigo._native.Array)
        self.assertIs(zigo.sum_i64, zigo._native.sum_i64)
        self.assertIs(zigo.sum_squares, zigo._native.sum_squares)

    def test_reductions(self):
        for data in [[], [-3, 4], list(range(-1000, 1000))]:
            values = array("q", data)
            self.assertEqual(zigo.sum_i64(values), sum(data))
            self.assertEqual(zigo.sum_squares(values), sum(x*x for x in data))
            values.append(0)  # Resizing requires that the export was released.
        raw = bytearray(17)
        view = memoryview(raw)[1:].cast("q")
        view[0], view[1] = 3, -2
        self.assertEqual(zigo.sum_i64(view.toreadonly()), 1)

    def test_buffer_errors(self):
        for fn in [zigo.sum_i64, zigo.sum_squares]:
            for bad in [[], array("d", [1.0]), array("Q", [1]), b"12345678"]:
                with self.assertRaises(TypeError):
                    fn(bad)
            with self.assertRaises(BufferError):
                fn(memoryview(array("q", range(4)))[::2])
            with self.assertRaises(TypeError):
                fn(memoryview(bytearray(32)).cast("q", shape=[2, 2]))

    def test_reduction_overflow(self):
        maximum = 2**63 - 1
        self.assertEqual(zigo.sum_i64(array("q", [maximum, 1, -1])), maximum)
        for fn, data in [(zigo.sum_i64, [maximum, 1]),
                         (zigo.sum_i64, [-2**63, -1]),
                         (zigo.sum_squares, [maximum]),
                         (zigo.sum_squares, [2**31, 2**31])]:
            values = array("q", data)
            with self.assertRaises(OverflowError):
                fn(values)
            values.append(0)


class ArrayTests(unittest.TestCase):
    def test_constructor(self):
        for data in [[1, 2], (1, 2), range(1, 3), iter([1, 2]), array("q", [1, 2]),
                     memoryview(array("q", [1, 0, 2]))[::2], zigo.Array([1, 2])]:
            a = zigo.Array(data)
            self.assertEqual(a.tolist(), [1, 2])
            self.assertEqual(list(a), [1, 2])
            self.assertEqual(len(a), 2)
            self.assertEqual(repr(a), "zigo.Array([1, 2])")
        for source in [[1, 2], array("q", [1, 2])]:
            a = zigo.Array(source)
            source[0] = 100
            self.assertEqual(a[0], 1)

    def test_invalid_input(self):
        for value in [1, None, [1.5], ["3"], iter([1, None])]:
            with self.assertRaises(TypeError):
                zigo.Array(value)
        with self.assertRaises(OverflowError):
            zigo.Array([2**63])
        with self.assertRaises(TypeError):
            zigo.Array(data=[1])

        def broken():
            yield 1
            raise RuntimeError("iterator failed")

        with self.assertRaisesRegex(RuntimeError, "iterator failed"):
            zigo.Array(broken())

    def test_indexing(self):
        a = zigo.Array(range(6))
        self.assertEqual(a[-1], 5)
        self.assertEqual(a[::-2].tolist(), [5, 3, 1])
        self.assertEqual(a[1:-1].tolist(), [1, 2, 3, 4])
        for i in [6, -7, 2**100]:
            with self.assertRaises(IndexError):
                a[i]
        with self.assertRaises(ValueError):
            a[::0]
        with self.assertRaises(TypeError):
            a[0] = 0

    def test_buffer_lifetime(self):
        view = memoryview(zigo.Array([-1, 0, 1]))
        self.assertTrue(view.readonly)
        self.assertEqual(view.format, "q")
        self.assertEqual(view.shape, (3,))
        self.assertEqual(view.strides, (8,))
        self.assertEqual(view.tolist(), [-1, 0, 1])
        self.assertEqual(zigo.sum_squares(view), 2)
        self.assertEqual(zigo.sum_i64(view.obj), 0)
        with self.assertRaises(TypeError):
            view[0] = 9

    def test_ops(self):
        a, b = zigo.Array([3, -5]), zigo.Array([2, 2])
        self.assertEqual((a + b).tolist(), [5, -3])
        self.assertEqual((a - b).tolist(), [1, -7])
        self.assertEqual((a * b).tolist(), [6, -10])
        self.assertEqual((a // b).tolist(), [1, -3])
        self.assertEqual((10 - a).tolist(), [7, 15])
        self.assertEqual((5 // a).tolist(), [1, -1])
        self.assertEqual((2 * a + 1).tolist(), [7, -9])
        self.assertEqual(a.tolist(), [3, -5])

    def test_op_errors(self):
        a = zigo.Array([1, 0])
        with self.assertRaises(ValueError):
            a + zigo.Array([1])
        with self.assertRaises(TypeError):
            a * 1.25
        with self.assertRaises(ZeroDivisionError):
            10 // a
        with self.assertRaises(OverflowError):
            zigo.Array([2**63 - 1]) + 1
        with self.assertRaises(OverflowError):
            zigo.Array([-2**63]) // -1

    def test_stats(self):
        a = zigo.Array([-4, 2, 5])
        self.assertEqual((a.min(), a.max(), a.sum(), a.mean()), (-4, 5, 3, 1.0))
        self.assertEqual(a.sum_squares(), 45)
        large = zigo.Array([2**62, 2**62])
        self.assertEqual(large.mean(), float(2**62))
        with self.assertRaises(OverflowError):
            large.sum()
        empty = zigo.Array()
        self.assertEqual(empty.sum(), 0)
        self.assertEqual(memoryview(empty).tolist(), [])
        for method in [empty.min, empty.max, empty.mean]:
            with self.assertRaises(ValueError):
                method()


class ArrayViewTests(unittest.TestCase):
    def test_layout(self):
        a = zigo.Array(range(10))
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
        a = zigo.Array(range(10))[::-2]
        b = a[::-1]
        self.assertEqual((a + b).tolist(), [10] * 5)
        self.assertEqual((2 * a - 1).tolist(), [17, 13, 9, 5, 1])
        self.assertEqual((20 // b).tolist(), [20, 6, 4, 2, 2])
        self.assertEqual((a.sum(), a.sum_squares()), (25, 165))
        self.assertEqual((a.min(), a.max(), a.mean()), (1, 9, 5.0))
        self.assertEqual((zigo.sum_i64(a), zigo.sum_squares(a)), (25, 165))
        with self.assertRaises(OverflowError):
            zigo.Array([2**63 - 1, 0, 1])[::2].sum()

    def test_copy_and_pin(self):
        source = array("q", range(8))
        a = zigo.Array.from_buffer(source)
        b = a[::-1][1::2]
        self.assertIs(a.base, source)
        snapshots = [b.copy(), zigo.Array(b), b + 0]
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
        a = zigo.Array(range(6))
        for step in [2**100, -2**100]:
            b = a[::step][::-1]
            self.assertEqual(b.tolist(), list(range(6))[::step][::-1])
        for b in [a[4:2], a[1:1:-1][::-1], zigo.Array()[::-1]]:
            self.assertEqual(memoryview(b).tolist(), [])
            self.assertEqual(b.sum(), 0)
            self.assertEqual(b.copy().tolist(), [])

    def test_cycle_through_slice(self):
        class Owner(array):
            pass

        data = Owner("q", range(5))
        ref = weakref.ref(data)
        data.view = zigo.Array.from_buffer(data)[::-1]
        del data
        gc.collect()
        self.assertIsNone(ref())


class BorrowTests(unittest.TestCase):
    def test_pin_until_last_view_released(self):
        data = array("q", [1, 2])
        a = zigo.Array.from_buffer(data)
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
        owner.view = zigo.Array.from_buffer(owner)
        del owner
        gc.collect()
        self.assertIsNone(ref())

    def test_no_implicit_copy(self):
        with self.assertRaises(TypeError):
            zigo.Array.from_buffer([1, 2])
        wrong = array("d", [1.0])
        with self.assertRaises(TypeError):
            zigo.Array.from_buffer(wrong)
        wrong.append(2.0)
        a = zigo.Array.from_buffer(array("q"))
        self.assertEqual(a.tolist(), [])
        self.assertEqual(a.sum(), 0)


@unittest.skipIf(np is None, "install zigo[numpy] for NumPy interoperability tests")
class NumPyTests(unittest.TestCase):
    def test_roundtrip(self):
        source = np.arange(6, dtype=np.int64)[1:5]
        borrowed = zigo.Array.from_buffer(source)
        copied = zigo.Array(source)
        exported = np.asarray(borrowed, copy=False)
        self.assertTrue(np.shares_memory(source, exported))
        self.assertFalse(np.shares_memory(source, np.asarray(copied, copy=False)))
        self.assertEqual(source.ctypes.data, exported.ctypes.data)
        self.assertFalse(exported.flags.writeable)
        source[0] = -1
        self.assertEqual(borrowed[0], -1)
        self.assertEqual(exported[0], -1)
        self.assertEqual(copied[0], 1)
        self.assertEqual(borrowed.sum(), 8)
        self.assertEqual(zigo.sum_i64(source), 8)
        self.assertEqual(zigo.sum_squares(source), 30)
        self.assertEqual((borrowed * 2).tolist(), [-2, 4, 6, 8])
        self.assertEqual(borrowed[::-1].tolist(), [4, 3, 2, -1])

    def test_nested_zero_copy(self):
        source = np.arange(12, dtype=np.int64)
        a = zigo.Array.from_buffer(source)
        b = a[2:11:2][::-1]
        result = np.asarray(b, copy=False)
        self.assertTrue(np.shares_memory(result, source))
        self.assertEqual(result.strides, (-16,))
        self.assertEqual(result.ctypes.data, source.ctypes.data + b.offset)
        self.assertFalse(result.flags.writeable)
        self.assertFalse(np.shares_memory(result, np.asarray(b.copy())))
        del a, b
        source[8] = -8
        self.assertEqual(result.tolist(), [10, -8, 6, 4, 2])

    def test_readonly_lifetime(self):
        owner = np.arange(4, dtype=np.int64)
        owner.flags.writeable = False
        ref = weakref.ref(owner)
        exported = np.asarray(zigo.Array.from_buffer(owner), copy=False)
        del owner
        gc.collect()
        self.assertIsNotNone(ref())
        self.assertEqual(exported.tolist(), [0, 1, 2, 3])
        del exported
        gc.collect()
        self.assertIsNone(ref())

    def test_empty_and_unaligned(self):
        empty = zigo.Array.from_buffer(np.empty(0, dtype=np.int64))
        self.assertEqual(np.asarray(empty, copy=False).shape, (0,))
        source = np.frombuffer(bytearray(17), offset=1, dtype=np.int64)
        a = zigo.Array.from_buffer(source)
        source[:] = [3, -5]
        self.assertEqual(a.sum(), -2)
        self.assertTrue(np.shares_memory(source, np.asarray(a, copy=False)))

    def test_incompatible(self):
        for dtype in [np.int32, np.uint64, np.float64, np.dtype("i8").newbyteorder("S")]:
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                zigo.Array.from_buffer(np.arange(4, dtype=dtype))
        with self.assertRaises(TypeError):
            zigo.Array.from_buffer(np.zeros((2, 3), dtype=np.int64))
        strided = np.arange(6, dtype=np.int64)[::2]
        with self.assertRaises(BufferError):
            zigo.Array.from_buffer(strided)
        self.assertEqual(zigo.Array(strided).tolist(), [0, 2, 4])


if __name__ == "__main__":
    unittest.main()
