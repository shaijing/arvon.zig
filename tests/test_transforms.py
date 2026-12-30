"""Functional derivatives, primitive registration and vectorized batch axes."""

import math
import unittest

import arvon as z
from arvon import Tensor as T


class TransformTests(unittest.TestCase):
    def test_primitives(self):
        p = z.primitives["matmul"]
        self.assertEqual(p.kind, "matmul")
        self.assertEqual(p.rule, "bilinear")
        a = T([[2.0, 3.0]])
        b = T([1.0, 2.0])
        self.assertEqual(p.abstract_eval(a, b), {"shape": (1,), "dtype": "float64"})
        self.assertEqual(p.bind(a, b).tolist(), [8])
        self.assertEqual(z.jvp(p, (a, b), (a, b))[1].tolist(), [16])
        with self.assertRaises(TypeError):
            z.primitives["fill"](a, 1)

    def test_vjp_independent_and_reusable(self):
        x = T([2.0, 3.0], requires_grad=True)
        w = T([3.0, 4.0], requires_grad=True)
        (w + x).sum().backward()
        y, pull = z.vjp(lambda a, b, c: (a * b + w * a, a.sum()), x, x, x)
        self.assertFalse(y[0].requires_grad)
        self.assertEqual(y[0].tolist(), [10, 21])
        for n in (1.0, 2.0, 1.0):
            dx, dy, dz = pull((T([n, n]), T(n)))
            self.assertEqual(dx.tolist(), [6 * n, 8 * n])
            self.assertEqual(dy.tolist(), [2 * n, 3 * n])
            self.assertEqual(dz.tolist(), [0, 0])
        self.assertEqual(x.grad.tolist(), [1, 1])
        self.assertEqual(w.grad.tolist(), [1, 1])

    def test_adjoint_with_views_and_broadcast(self):
        a = T([[[1.0, 2.0]], [[3.0, 4.0]]])
        b = T([[2.0, 1.0], [1.0, 2.0]])
        u = a + 0.5
        v = b / 3
        w = T([[1.0, 2.0], [3.0, 4.0]])

        def f(x, y):
            dot = (x[::-1] @ y.T).reshape(2, 2)
            return ((dot + x[0]) / y[1]).sqrt().log().exp()

        y, dy = z.jvp(f, (a, b), (u, v))
        out, pull = z.vjp(f, a, b)
        da, db = pull(w)
        self.assertEqual(y.tolist(), out.tolist())
        self.assertAlmostEqual(
            (dy * w).sum(), (da * u).sum() + (db * v).sum(), places=11
        )
        eps = 1e-5
        fd = (f(a + eps * u, b + eps * v) - f(a - eps * u, b - eps * v)) / (2 * eps)
        self.assertLess((dy - fd).abs().max(), 1e-8)

    def test_extrema_and_broadcasted_views(self):
        x = T([[-2.0, -2.0], [0.0, 3.0]])
        dx = T([[2.0, 4.0], [10.0, 6.0]])
        _, (a, b, c) = z.jvp(
            lambda q: (q.abs().mean(1), q.min(1), q.max(1)), (x,), (dx,)
        )
        self.assertEqual(a.tolist(), [-3.0, 3.0])
        self.assertEqual(b.tolist(), [3.0, 10.0])
        self.assertEqual(c.tolist(), [3.0, 6.0])
        _, y = z.jvp(lambda t: t[0].expand(3, 2).T[:, ::-1], (x,), (dx,))
        self.assertEqual(y.tolist(), [[2] * 3, [4] * 3])

    def test_jet_factorial_and_product(self):
        x = T(2.0)
        one, zero = T(1.0), T(0.0)
        for scaled, expected in [(True, [12, 12, 6, 0]), (False, [12, 6, 1, 0])]:
            val, terms = z.jet(
                lambda q: q * q * q,
                (x,),
                ((one, zero, zero, zero),),
                factorial_scaled=scaled,
            )
            self.assertEqual(val.item(), 8)
            self.assertEqual([v.item() for v in terms], expected)
        _, terms = z.jet(
            z.sum_squares, (T([1.0, 2.0]),), ((T([2.0, 3.0]), T([1.0, 1.0])),)
        )
        self.assertEqual([v.item() for v in terms], [16, 32])
        _, terms = z.jet(
            z.matmul,
            (T([1.0, 2.0]), T([3.0, 4.0])),
            ((T([2.0, 1.0]), T([0.0, 0.0])), (T([1.0, 2.0]), T([0.0, 0.0]))),
        )
        self.assertEqual([v.item() for v in terms], [15, 8])

    def test_jet_analytic(self):
        for fun, expected in (
            (z.exp, [math.e] * 3),
            (z.log, [1.0, -1.0, 2.0]),
            (z.sqrt, [0.5, -0.25, 0.375]),
            (lambda x: 1 / x, [-1.0, 2.0, -6.0]),
        ):
            _, terms = z.jet(fun, (T(1.0),), ((T(1.0), T(0.0), T(0.0)),))
            for got, want in zip(terms, expected, strict=True):
                self.assertAlmostEqual(got.item(), want, places=12)

    def test_linear_transpose_and_errors(self):
        a = T([[1.0, 2.0], [3.0, 4.0]])
        t = z.trans(lambda x, y: a @ x + y / 2, T([2.0, 1.0]), T(0.0))
        x, y = t(T([1.0, 2.0]))
        self.assertEqual(x.tolist(), [7, 10])
        self.assertEqual(y.item(), 1.5)
        with self.assertRaises(ValueError):
            z.trans(lambda x: x * x, T(1.0))(T(1.0))
        with self.assertRaises(ValueError):
            z.trans(lambda x: x + 1, T(1.0))
        with self.assertRaises(ValueError):
            z.jvp(z.exp, (a,), (T(1.0),))
        with self.assertRaises(TypeError):
            z.jvp(lambda x: x // 2, (a,), (a,))
        with self.assertRaises(TypeError):
            z.vjp(z.exp, T([1, 2]))
        with self.assertRaises(ValueError):
            z.jet(z.add, (a, a), ((a,), (a, a)))
        _, pull = z.vjp(lambda x: x * x, a)
        with self.assertRaises(ValueError):
            pull(T(1.0))
        self.assertEqual(pull(a)[0].tolist(), (2 * a * a).tolist())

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
        self.assertEqual(z.jvp(vectors, (x, x), (x, x))[1].tolist(), [10, 50, 122])
        _, pull = z.vjp(z.batch(lambda q: q.sum_squares()), x)
        self.assertEqual(pull(T([1.0, 1.0, 1.0]))[0].tolist(), (2 * x).tolist())

    def test_empty_batch_and_nested_trace_guard(self):
        x = T([1.0, 2.0])
        empty = x.expand(0, 2)
        self.assertEqual(z.batch(lambda q: q.reshape(-1))(empty).shape, (0, 2))
        self.assertEqual(z.batch(z.sum)(empty).shape, (0,))
        self.assertEqual(z.vjp(z.sum, empty)[1](T(1.0))[0].shape, (0, 2))
        with self.assertRaises(NotImplementedError):
            z.jvp(lambda a: z.jvp(z.exp, (a,), (a,))[1], (x,), (x,))
        self.assertEqual(z.jvp(lambda a: a, (x,), (x,))[1].tolist(), x.tolist())
