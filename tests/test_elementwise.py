import unittest
from array import array

import arvon as z


class ElementwiseTests(unittest.TestCase):
    def test_strided_constructor_cast_and_broadcast_copy(self):
        source = memoryview(array("i", range(12)))[::-2]
        self.assertEqual(z.Tensor(source).tolist(), list(source))
        x = z.Tensor(source, "float32")
        self.assertEqual(x.tolist(), list(source))
        out = z.Tensor([[0] * 4 for _ in range(6)], "float32")
        out[:, ::2].copy_(x.reshape(6, 1))
        out[::-1, 1::2].fill_(3.5)
        self.assertEqual(out.tolist(), [[n, 3.5, n, 3.5] for n in source])

    def test_integer_unary_failure_preserves_output(self):
        for i in (1, 66):
            data = [5] * 67
            data[i] = -128
            x = z.Tensor(data, "int8")
            with self.assertRaises(OverflowError):
                z.neg(x, out=x)
            self.assertEqual(x.tolist(), data)

    def test_parallel_conversion_failure_preserves_destination(self):
        n = 2 * 128 * 1024 + 7
        x = z.Tensor(array("b", [1]) * n)
        y = array("h", [1]) * n
        y[-1] = 127
        with self.assertRaises(OverflowError):
            x.add_(z.Tensor(y))
        self.assertEqual(x.sum().item(), n)
