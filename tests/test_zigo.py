from array import array
from importlib.machinery import ExtensionFileLoader
import unittest

import zigo


class ExtensionTests(unittest.TestCase):
    def test_native(self):
        self.assertIsInstance(zigo._native.__loader__, ExtensionFileLoader)
        self.assertIs(zigo.add, zigo._native.add)
        self.assertEqual(zigo.add.__module__, "zigo._native")
        self.assertEqual(zigo.add.__doc__, "Add two signed 64-bit integers.")

    def test_add(self):
        self.assertEqual(zigo.add(40, 2), 42)
        self.assertEqual(zigo.add(-(2**63), 2**63 - 1), -1)

    def test_overflow(self):
        for args in [(2**63, 0), (2**63 - 1, 1), (-(2**63), -1)]:
            with self.subTest(args=args), self.assertRaises(OverflowError):
                zigo.add(*args)

    def test_invalid_arguments(self):
        for args in [(), (1,), (1, 2, 3), ("1", 2)]:
            with self.subTest(args=args), self.assertRaises(TypeError):
                zigo.add(*args)

    def test_fastcall(self):
        self.assertEqual(zigo.add(-1, -1), -2)
        with self.assertRaises(TypeError):
            zigo.add(a=1, b=2)
        with self.assertRaises(TypeError):
            zigo.add(1, None)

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


if __name__ == "__main__":
    unittest.main()
