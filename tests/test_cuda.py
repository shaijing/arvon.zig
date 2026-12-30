"""Optional cuBLAS integration tests with CPU tensors as the reference."""

import unittest

import arvon


@unittest.skipUnless(arvon.cuda_available(), "CUDA runtime, GPU and cuBLAS required")
class CudaMatmulTests(unittest.TestCase):
    def check_matmul(self, a, b):
        expected = a @ b
        actual = arvon.matmul(a, b, backend="cuda")
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.tolist(), expected.tolist())

    def test_precision_and_strided_batches(self):
        for dtype in ("float16", "bfloat16", "float32", "float64"):
            with self.subTest(dtype=dtype):
                a = arvon.Tensor(range(24), dtype).reshape(2, 3, 4)
                self.check_matmul(a, a.transpose(-2, -1))

    def test_vector_and_broadcast(self):
        a = arvon.Tensor(range(24), "float32").reshape(2, 3, 4)
        v = arvon.Tensor([1, -1, 2, -2], "float32")
        self.check_matmul(v, v[::-1])
        self.check_matmul(a, v)
        self.check_matmul(v, a.transpose(-1, -2))
        self.check_matmul(a[:, None, ::-1], a.transpose(-1, -2)[None])

    def test_empty_and_aliased_output(self):
        empty = arvon.Tensor([], "float32").reshape(2, 3, 0)
        self.check_matmul(empty, empty.transpose(1, 2))
        self.check_matmul(empty.transpose(1, 2), empty)
        a = arvon.Tensor([[1, 2], [3, 4]], "float64")
        out = a.T
        expected = a @ a
        self.assertIs(arvon.matmul(a, a, backend="cuda", out=out), out)
        self.assertEqual(out.tolist(), expected.tolist())

    def test_unsupported_dtype(self):
        a = arvon.Tensor([1, 2])
        with self.assertRaises(TypeError):
            arvon.matmul(a, a, backend="cuda")
        with self.assertRaises(TypeError):
            arvon.matmul(a.astype("float32"), a.astype("float64"), backend="cuda")
