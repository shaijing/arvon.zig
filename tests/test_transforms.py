"""Primitive registration and vectorized batch axes."""

import unittest

import arvon as z
from arvon import Tensor as T


class TransformTests(unittest.TestCase):
    def test_primitives(self):
        p = z.primitives["matmul"]
        self.assertEqual(p.kind, "matmul")
        a = T([[2.0, 3.0]])
        b = T([1.0, 2.0])
        self.assertEqual(p.abstract_eval(a, b), {"shape": (1,), "dtype": "float64"})
        self.assertEqual(p.bind(a, b).tolist(), [8])
        with self.assertRaises(TypeError):
            z.primitives["fill"](a, 1)

    def test_batch_elementwise_and_reduction(self):
        x = T([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        seen = []

        def f(a, b):
            seen.append(a.shape)
            v = z.sub(5, a) + b
            return v, v.sum(), v.sum_squares(), v.max()

        result = z.batch(f, in_axes=(1, None), out_axes=(1, 0, 0, 0))(x, T([1.0, 2.0]))
        self.assertEqual(seen, [(2,)])
        self.assertEqual(
            [q.tolist() for q in result],
            [[[5, 4, 3], [3, 2, 1]], [8, 6, 4], [34, 20, 10], [5, 4, 3]],
        )
        self.assertEqual(z.vmap(lambda q: -abs(q[1] - q[0]))(x).tolist(), [-1, -1])
        self.assertEqual(z.batch(lambda q: q.mean())(x[0]).tolist(), [1, 2, 3])
        with self.assertRaises(ValueError):
            z.batch(z.add)(x, x.T)
        with self.assertRaises(TypeError):
            z.batch(lambda q: z.add(q, 1, out=q))(x)

    def test_batch_contractions_and_composition(self):
        x = T([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        vectors = z.batch(z.matmul)
        self.assertEqual(vectors(x, x).tolist(), [5, 25, 61])
        m = T([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(z.batch(z.matmul, (0, None))(x, m).tolist(), (x @ m).tolist())
        self.assertEqual(z.batch(lambda q: m @ q)(x).tolist(), (x @ m.T).tolist())

    def test_empty_batch(self):
        x = T([1.0, 2.0])
        empty = x.expand(0, 2)
        self.assertEqual(z.batch(lambda q: q.reshape(-1))(empty).shape, (0, 2))
        self.assertEqual(z.batch(z.sum)(empty).shape, (0,))
