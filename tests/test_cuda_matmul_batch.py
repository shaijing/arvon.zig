"""Shared operands, partially regular batches and CUDA Graph replay."""

import unittest
from math import prod

import arvon as z


def data(*shape):
    return z.Tensor([i % 13 - 6 for i in range(prod(shape))], "float32").view(shape)


@unittest.skipUnless(z.cuda_available(), "requires CUDA and cuBLAS")
class BatchMatmul(unittest.TestCase):
    def check(self, a, b, left=lambda x: x, right=lambda x: x):
        expected = left(a) @ right(b)
        x, y = left(a.cuda()), right(b.cuda())
        actual = x @ y
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.tolist(), expected.tolist())

    def test_shared_weight(self):
        # The nonzero origin and row padding must survive folding into M.
        self.check(data(2, 3, 5, 9), data(4, 7), lambda a: a[..., 1:8], lambda b: b.T)
        self.check(data(2, 3, 5, 7), data(7), lambda a: a[::-1])
        self.check(data(3, 7, 5), data(7, 4), lambda a: a.transpose(-2, -1))
        self.check(data(3, 5, 7), data(7, 4), right=lambda b: b.expand(3, 7, 4))

    def test_partial_batches(self):
        # Fold just the last batch dimension and stride over the first.
        self.check(data(3, 4, 2, 5), data(3, 1, 5, 7))
        self.check(data(3, 4, 2, 5), data(3, 1, 5, 7), lambda a: a[::-1])
        # Both operands advance in the inner run. Outer axes are irregular.
        self.check(data(2, 1, 3, 4, 5), data(1, 2, 3, 5, 6))
        # Cross broadcast with odd dimensions and a transposed right operand.
        self.check(
            data(3, 1, 5, 7), data(1, 4, 3, 7), right=lambda b: b.transpose(-2, -1)
        )

    def test_irregular_pointer_arrays(self):
        # Reverse a matrix batch and change its origin on each stream.
        a, b = data(9, 3, 5), data(8, 5, 4)
        x, y = a.cuda(), b.cuda()
        streams = [z.cuda.Stream(), z.cuda.Stream()]
        pending = []
        for i in range(20):
            with z.cuda.stream(streams[i % 2]):
                pending.append(x[i % 2 : i % 2 + 8][::-1] @ y)
        z.cuda.empty_cache()
        for i, result in enumerate(pending):
            expected = a[i % 2 : i % 2 + 8][::-1] @ b
            self.assertEqual(result.tolist(), expected.tolist())

        # An identical input and output pointer table can be in flight on
        # another stream. Replay must not reuse the temporary device table.
        out = pending[0]
        graph = z.cuda.CUDAGraph()
        lhs = x[:8][::-1]
        for stream in streams * 3:
            with z.cuda.stream(stream):
                z.matmul(lhs, y, out=out)
        with z.cuda.graph(graph, stream=streams[0]):
            z.matmul(lhs, y, out=out)
        z.cuda.empty_cache()
        out.zero_()
        graph.replay()
        self.assertEqual(out.tolist(), (a[:8][::-1] @ b).tolist())

    def test_shared_input_graph_replay(self):
        a, b = data(8, 1, 8, 8), data(1, 4, 8, 8)
        x, y = a.cuda(), b.cuda()
        stream = z.cuda.Stream()
        graph = z.cuda.CUDAGraph()
        with z.cuda.stream(stream):
            out = x @ y
            with z.cuda.graph(graph, stream=stream):
                z.matmul(x, y, out=out)
        z.cuda.empty_cache()
        with z.cuda.stream(z.cuda.Stream()):
            x.fill_(2)
            out.zero_()
            graph.replay()
        a.fill_(2)
        self.assertEqual(out.tolist(), (a @ b).tolist())
