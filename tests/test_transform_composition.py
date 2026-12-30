"""Trace levels, redispatch and composable primitive rules."""

import unittest

import arvon as z
from arvon import Tensor as T
from arvon.tracing import current_transform, traceable


class CompositionTests(unittest.TestCase):
    def test_repeated_batch_and_outer_capture(self):
        x = T([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        y = T([1.0, 2.0])
        outer = z.batch(lambda row: z.batch(lambda a: z.sub(row, a))(y))
        self.assertEqual(
            outer(x).tolist(), [[[0, 1, 2], [-1, 0, 1]], [[3, 4, 5], [2, 3, 4]]]
        )
        self.assertEqual(
            z.batch(z.batch(lambda a: a + a))(x).tolist(), (x + x).tolist()
        )
        f = z.batch(z.batch(z.matmul))
        block = x.reshape(1, 2, 3).expand(4, 2, 3)
        self.assertEqual(f(block, block).tolist(), [[14, 77]] * 4)

    def test_framed_outputs_and_axis_order(self):
        x = T(range(24), "float64").reshape(2, 3, 4)
        f = z.batch(
            z.batch(lambda v: v.sum(), in_axes=1, out_axes=0), in_axes=1, out_axes=1
        )
        self.assertEqual(f(x).tolist(), x.sum(0).T.tolist())
        y = z.batch(lambda row: z.batch(lambda _: row)(T([1.0, 2.0])))(x)
        self.assertEqual(y.tolist(), x.unsqueeze(1).expand(2, 2, 3, 4).tolist())
        empty = T([], "float64").reshape(0, 3, 4)
        self.assertEqual(z.batch(z.batch(z.sum))(empty).shape, (0, 3))

    def test_repeated_forward_and_reverse(self):
        x, dx = T([1.0, 2.0], requires_grad=True), T([1.0, 1.0])

        def cube(a):
            return a * a * a

        def first(a):
            return z.jvp(cube, (a,), (dx,))[1]

        def adjoint(a):
            return z.vjp(cube, a)[1](dx)[0]

        for f in (first, adjoint):
            value, derivative = z.jvp(f, (x,), (dx,))
            self.assertEqual(value.tolist(), [3, 12])
            self.assertEqual(derivative.tolist(), [6, 12])
            _, pull = z.vjp(f, x)
            self.assertEqual(pull(dx)[0].tolist(), [6, 12])
            self.assertEqual(pull(dx * 2)[0].tolist(), [12, 24])
        self.assertIsNone(x.grad)

    def test_batch_inside_and_outside_ad(self):
        x = T([[1.0, 2.0], [3.0, 4.0]])
        dx = T([1.0, 1.0])
        outer = z.batch(lambda a: z.jvp(z.sum_squares, (a,), (dx,))[1])
        _, inner = z.jvp(z.batch(z.sum_squares), (x,), (dx.expand(x.shape),))
        self.assertEqual(outer(x).tolist(), inner.tolist())
        self.assertEqual(inner.tolist(), [6, 14])
        grad = z.batch(lambda a: z.vjp(z.sum_squares, a)[1](T(1.0))[0])
        self.assertEqual(grad(x).tolist(), (x * 2).tolist())
        dot = z.batch(lambda a: z.vjp(z.matmul, a, a)[1](T(1.0)))
        left, right = dot(x)
        self.assertEqual(left.tolist(), x.tolist())
        self.assertEqual(right.tolist(), x.tolist())

    def test_nested_contraction_and_broadcast_adjoint(self):
        x = T([[1.0, 2.0], [3.0, 4.0]])
        w = T([2.0, -3.0])
        c = T(1.0)

        def loss(a, b):
            return ((a @ w + b) * (a @ w)).sum()

        def grad(a):
            return z.vjp(loss, a, c)[1](T(1.0))

        _, (dx, dc) = z.jvp(grad, (x,), (x,))
        self.assertEqual(dx.tolist(), ((2 * (x @ w)).unsqueeze(1) * w).tolist())
        self.assertEqual(dc.item(), (x @ w).sum())
        g = T([3.0, 5.0])
        self.assertEqual(
            z.trans(traceable(lambda q: x @ q), w)(g)[0].tolist(), (x.T @ g).tolist()
        )

    def test_composable_jets(self):
        x, dx = T([[1.0, 2.0], [3.0, 4.0]]), T([1.0, 1.0])

        def terms(q):
            return z.jet(lambda a: a * a * a, (q,), ((dx, dx),))[1]

        first, second = z.batch(terms)(x)
        self.assertEqual(first.tolist(), (3 * x * x).tolist())
        self.assertEqual(second.tolist(), (3 * x * x + 6 * x).tolist())
        a = T([2.0, 3.0])

        def reciprocal(x):
            return 1 / x

        for scaled in (True, False):
            inputs = ((dx, dx, dx),)
            _, ref = z.jet(reciprocal, (a,), inputs, factorial_scaled=scaled)
            _, out = z.jet(traceable(reciprocal), (a,), inputs, factorial_scaled=scaled)
            for left, right in zip(out, ref, strict=True):
                self.assertLess((left - right).abs().max(), 1e-12)

    def test_scope_recovery(self):
        x = T([1.0, 2.0])
        captured = []

        def fail(a):
            captured.append(a)
            raise ArithmeticError

        with self.assertRaises(ArithmeticError):
            z.batch(z.batch(fail))(x.reshape(1, 2))
        self.assertIsNone(current_transform())
        with self.assertRaisesRegex(RuntimeError, "escaped"):
            z.batch(lambda a: captured[0] + a)(x)
        self.assertIsNone(current_transform())
        self.assertEqual(z.batch(lambda a: a + a)(x).tolist(), [2, 4])

    def test_metadata_under_nested_mapping(self):
        matmul = z.primitives["matmul"]
        self.assertEqual(matmul.promotion, "standard")
        self.assertEqual(matmul.alias, "fresh")
        self.assertEqual(matmul.effects, "pure")
        self.assertIs(matmul.supports_out, True)
        self.assertIs(matmul.supports_inplace, False)
        self.assertEqual(matmul.coverage["cpu"], "full")
        self.assertEqual(matmul.coverage["cuda"], "partial")
        with self.assertRaises(TypeError):
            matmul.coverage["cpu"] = "missing"
        seen = []

        def inspect(row):
            seen.append(matmul.abstract_eval(row, row))
            return row @ row

        values = T(range(24), "float32").reshape(2, 3, 4)
        self.assertEqual(z.batch(z.batch(inspect))(values).shape, (2, 3))
        self.assertEqual(seen, [{"shape": (), "dtype": "float32"}])

    def test_symbolic_reverse_preserves_saved_values_and_rejects_bad_seeds(self):
        x = T([1.0, 2.0])
        w = T([3.0, 5.0])
        _, pull = z.vjp(traceable(lambda a: ((a * a) @ w, a.sum())), x)
        x.zero_()
        w.zero_()
        with self.assertRaises(ValueError):
            pull((T([1.0]), T(2.0)))
        self.assertEqual(pull((T(1.0), T(2.0)))[0].tolist(), [8, 22])
        self.assertEqual(pull((T(2.0), T(1.0)))[0].tolist(), [13, 41])
