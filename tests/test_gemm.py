"""CPU matmul block boundaries, strided operands and destination safety."""

import unittest

import zigo
from zigo import Tensor


class GemmTests(unittest.TestCase):
    def test_depth_and_tile_tails(self):
        # Integer-valued floats make this oracle exact even with fused operations.
        for dtype in ("float32", "float64"):
            for m, k, n in (
                (1, 1, 17),
                (5, 255, 31),
                (6, 256, 32),
                (7, 257, 33),
                (8, 513, 19),
                (9, 17, 23),
                (10, 7, 25),
            ):
                with self.subTest(dtype=dtype, shape=(m, k, n)):
                    a = [(i % 7) - 3 for i in range(m * k)]
                    b = [(i % 11) - 5 for i in range(k * n)]
                    left = Tensor(a, dtype).reshape(m, k)
                    right = Tensor(b, dtype).reshape(k, n)
                    expected = [
                        [
                            sum(x * y for x, y in zip(a[i * k : (i + 1) * k], b[j::n]))
                            for j in range(n)
                        ]
                        for i in range(m)
                    ]
                    out = Tensor([float("nan")] * (m * n), dtype).reshape(m, n)
                    self.assertIs(zigo.matmul(left, right, out=out), out)
                    self.assertEqual(out.tolist(), expected)

    def test_unaligned_buffers_and_aliases(self):
        for dtype, width in (("float32", 4), ("float64", 8)):
            n = 35
            size = n * n * width
            raw = bytearray(size + 2)
            raw[0], raw[-1] = 31, 32
            matrix = Tensor.from_buffer(
                raw, dtype=dtype, count=n * n, offset=1
            ).reshape(n, n)
            values = [[i * n + j for j in range(n)] for i in range(n)]
            identity = Tensor(
                [[int(i == j) for j in range(n)] for i in range(n)], dtype
            )
            matrix.copy_(Tensor(values, dtype))
            self.assertIs(zigo.matmul(matrix, identity[::-1], out=matrix), matrix)
            self.assertEqual(matrix.tolist(), [row[::-1] for row in values])
            zigo.matmul(identity, identity, out=matrix)
            self.assertEqual(matrix.tolist(), identity.tolist())
            self.assertEqual((raw[0], raw[-1]), (31, 32))

    def test_strided_broadcast_and_transpose(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy unavailable")
        rng = np.random.default_rng(42)
        for dtype in ("float32", "float64"):
            a = rng.standard_normal((2, 1, 257, 11)).astype(dtype)
            b = rng.standard_normal((1, 3, 37, 257)).astype(dtype)
            x = a[::-1, :, ::-1, ::-1].swapaxes(-1, -2)
            y = b[:, :, ::-1, ::-1].swapaxes(-1, -2)
            expected = x.astype("float64") @ y.astype("float64")
            result = np.empty((2, 3, 37, 11), dtype=dtype).swapaxes(-1, -2)
            out = Tensor.from_buffer(result)
            zigo.matmul(Tensor.from_buffer(x), Tensor.from_buffer(y), out=out)
            tol = 4e-5 if dtype == "float32" else 1e-12
            np.testing.assert_allclose(result, expected, rtol=tol, atol=tol)
