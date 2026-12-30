"""CPU matmul block boundaries, strided operands and destination safety."""

import os
import unittest
from unittest.mock import patch

import arvon
from arvon import Tensor


class GemmTests(unittest.TestCase):
    def test_matrix_vector_both_orders_and_strides(self):
        # Exercise both vectorization directions, partial tiles and a worker
        # range that crosses a batch boundary.
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy unavailable")
        rng = np.random.default_rng(94)
        for dtype in ("float32", "float64"):
            m, k = 111, 269
            data = rng.integers(-4, 5, (3, m, k)).astype(dtype)
            x = rng.integers(-4, 5, k).astype(dtype)
            vec = Tensor.from_buffer(x)
            for base in (data, data.transpose(0, 2, 1).copy().transpose(0, 2, 1)):
                raw = bytearray(base.nbytes + 2)
                raw[0], raw[-1] = 17, 23
                a = np.ndarray(
                    base.shape, dtype, buffer=raw, offset=1, strides=base.strides
                )
                a[:] = base
                matrix = Tensor.from_buffer(a[::-1])
                expected = data[::-1] @ x
                for threads in ("1", "4"):
                    with patch.dict(os.environ, {"ARVON_NUM_THREADS": threads}):
                        np.testing.assert_array_equal(matrix @ vec, expected)
                        np.testing.assert_array_equal(
                            vec @ matrix.transpose(-1, -2), expected
                        )
                        np.testing.assert_array_equal(
                            matrix @ vec[::-1], data[::-1] @ x[::-1]
                        )
                self.assertEqual((raw[0], raw[-1]), (17, 23))
            self.assertEqual((vec @ vec).item(), x @ x)
            self.assertEqual((vec @ vec[::-1]).item(), x @ x[::-1])

    def test_narrow_products_and_strided_contraction(self):
        for dtype in ("float32", "float64", "float16", "bfloat16"):
            for n in (3, 7, 33):
                with self.subTest(dtype=dtype, n=n):
                    m, k = 7, 257
                    a = [i % 5 - 2 for i in range(m * k * 2)]
                    b = [i % 7 - 3 for i in range(k * n)]
                    left = Tensor(a, dtype).reshape(m, 2 * k)[:, ::-2]
                    right = Tensor(b, dtype).reshape(k, n)
                    expected = [
                        [
                            sum(
                                a[(i + 1) * 2 * k - 1 - 2 * t] * b[t * n + j]
                                for t in range(k)
                            )
                            for j in range(n)
                        ]
                        for i in range(m)
                    ]
                    self.assertEqual((left @ right).tolist(), expected)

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
                    self.assertIs(arvon.matmul(left, right, out=out), out)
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
            self.assertIs(arvon.matmul(matrix, identity[::-1], out=matrix), matrix)
            self.assertEqual(matrix.tolist(), [row[::-1] for row in values])
            arvon.matmul(identity, identity, out=matrix)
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
            arvon.matmul(Tensor.from_buffer(x), Tensor.from_buffer(y), out=out)
            tol = 4e-5 if dtype == "float32" else 1e-12
            np.testing.assert_allclose(result, expected, rtol=tol, atol=tol)

    def test_half_rounds_only_after_last_depth_block(self):
        for dtype, large in (("float16", 2048), ("bfloat16", 256)):
            # At the K=256 boundary, rounding large+1 to the output
            # precision would lose the unit before the cancellation.
            a = Tensor([large, 1] + [0] * 254 + [-large], dtype).expand(7, 257)
            b = Tensor([1], dtype).expand(257, 35)
            self.assertEqual((a @ b).tolist(), [[1] * 35] * 7)

    def test_half_strides_and_output_tails(self):
        for dtype in ("float16", "bfloat16"):
            a = Tensor([i % 13 - 6 for i in range(7 * 271)], dtype).reshape(7, 271)
            b = Tensor([i % 7 - 3 for i in range(271 * 269)], dtype).reshape(271, 269)
            for x, y in ((a, b), (a[::-1, ::-1], b[::-1, ::-1])):
                expected = (x.astype("float32") @ y.astype("float32")).astype(dtype)
                out = Tensor([0], dtype).expand(269, 7).copy().T
                self.assertIs(arvon.matmul(x, y, out=out), out)
                self.assertEqual(out.tolist(), expected.tolist())

    def test_thread_partitions(self):
        # Cross the work threshold for row, column and batch partitioning.
        cases = [
            ("float32", 1, 391, 257, 269),
            ("float16", 1, 125, 259, 805),
            ("bfloat16", 5, 131, 265, 153),
            ("float64", 2, 153, 201, 213),
        ]
        for dtype, batch, m, k, n in cases:
            with self.subTest(dtype=dtype):
                a = Tensor(range(m), dtype).reshape(m, 1).expand(m, k)
                b = (
                    Tensor(range(batch * n), dtype)
                    .reshape(batch, 1, n)
                    .expand(batch, k, n)
                )
                a = (a.copy() / 512).astype(dtype)
                b = (b.copy() / 512).astype(dtype)
                with patch.dict(os.environ, ARVON_NUM_THREADS="1"):
                    expected = a @ b
                with patch.dict(os.environ, ARVON_NUM_THREADS="4"):
                    actual = a @ b
                self.assertEqual(actual.tolist(), expected.tolist())

    def test_shared_right_panels(self):
        # Exercise multiple depth blocks, padded columns, full broadcast
        # and a partial batch broadcast in which the right matrices differ.
        k, n, m = 259, 35, 133
        for dtype in ("float32", "float16", "bfloat16", "float64"):
            x = Tensor([i % 5 - 2 for i in range(m * k)], dtype).reshape(m, k)
            a = x.expand(3, 2, m, k)
            right = Tensor([i % 7 - 3 for i in range(2 * n * k)], dtype).reshape(
                2, n, k
            )
            for b in (right[0].T[::-1], right.transpose(-1, -2)):
                with self.subTest(dtype=dtype, shape=b.shape):
                    with patch.dict(os.environ, ARVON_NUM_THREADS="1"):
                        reference = a @ b
                    with patch.dict(os.environ, ARVON_NUM_THREADS="4"):
                        out = a @ b
                        self.assertEqual(out.tolist(), reference.tolist())
                        b.fill_(0)
                        self.assertIs(arvon.matmul(a, b, out=out), out)
                        self.assertEqual(out.abs().max().item(), 0)

    def test_large_rectangles_with_partial_tiles(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy unavailable")
        rng = np.random.default_rng(270)
        for dtype in ("float32", "float64"):
            for m, k, n in ((257, 259, 269), (513, 129, 519), (257, 2048, 259)):
                a = rng.integers(-3, 4, (m, k)).astype(dtype)
                b = rng.integers(-3, 4, (k, n)).astype(dtype)
                expected = a @ b
                for x, y in ((a, b), (a.T.copy().T, b), (a, b.T.copy().T)):
                    with self.subTest(
                        dtype=dtype, shape=(m, k, n), strides=(x.strides, y.strides)
                    ):
                        left, right = Tensor.from_buffer(x), Tensor.from_buffer(y)
                        guard = np.full((m + 2, n), np.nan, dtype=dtype)
                        out = Tensor.from_buffer(guard[1:-1])
                        with patch.dict(os.environ, ARVON_NUM_THREADS="24"):
                            self.assertIs(arvon.matmul(left, right, out=out), out)
                        np.testing.assert_array_equal(guard[1:-1], expected)
                        self.assertTrue(np.isnan(guard[[0, -1]]).all())

    def test_transposed_panels_with_unaligned_inputs(self):
        # Odd extents exercise the row, column and depth tails. Alternating
        # signs and distinct values expose swapped lanes and reversed strides.
        m, k, n = 37, 263, 39

        def view(rows, cols, dtype, width):
            size = rows * cols
            t = Tensor.from_buffer(
                bytearray(1 + size * width), dtype=dtype, offset=1, count=size
            )
            t.copy_(Tensor([i % 11 - 5 for i in range(size)], dtype))
            return t.reshape(rows, cols)

        for dtype, width in (
            ("float16", 2),
            ("bfloat16", 2),
            ("float32", 4),
            ("float64", 8),
        ):
            a = view(k, m, dtype, width).T[:, ::-1]
            b = view(n, k, dtype, width).T[:, ::-1]
            expected = a.copy() @ b.copy()
            for x, y in ((a, b.copy()), (a.copy(), b), (a, b)):
                with self.subTest(dtype=dtype, strides=(x.strides, y.strides)):
                    self.assertEqual((x @ y).tolist(), expected.tolist())

    def test_grouped_batches_and_tuning_candidates(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("NumPy unavailable")
        rng = np.random.default_rng(113)
        # Cover a partial final group, independent batches, a broadcast
        # operand, direct and packed tiles, and non-aligned depth splits.
        for dtype, batch, m, k, n in (
            ("float32", 1025, 16, 16, 16),
            ("float32", 8, 64, 64, 64),
            ("float64", 2, 63, 64, 64),
            ("float32", 1, 127, 131, 128),
            ("float32", 1, 65, 263, 256),
        ):
            with self.subTest(dtype=dtype, batch=batch, shape=(m, k, n)):
                a = rng.integers(-3, 4, size=(batch, m, k)).astype(dtype)[::-1]
                b = rng.integers(-3, 4, size=(k, n)).astype(dtype)
                expected = a @ b
                left, right = Tensor.from_buffer(a), Tensor.from_buffer(b)
                result = np.empty_like(expected)
                out = Tensor.from_buffer(result)
                for threads, tune in ((1, "0"), (8, "1")):
                    with patch.dict(
                        os.environ,
                        {
                            "ARVON_NUM_THREADS": str(threads),
                            "ARVON_GEMM_AUTOTUNE": tune,
                        },
                    ):
                        # Reuse the same pointers while changing the data on
                        # every call, including all timed candidates.
                        for _ in range(14 if tune == "1" else 1):
                            b *= -1
                            expected *= -1
                            result.fill(np.nan)
                            arvon.matmul(left, right, out=out)
                            np.testing.assert_array_equal(result, expected)
