from array import array
from importlib.machinery import ExtensionFileLoader
import unittest

import zigo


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


if __name__ == "__main__":
    unittest.main()
