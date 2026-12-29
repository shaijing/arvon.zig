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
        for args in [(1,), (1, 2, 3), ("1", 2)]:
            with self.subTest(args=args), self.assertRaises(TypeError):
                zigo.add(*args)


if __name__ == "__main__":
    unittest.main()
