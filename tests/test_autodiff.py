"""Numerical and composition checks for frontend differentiation."""

import unittest

import arvon as z
from arvon import AbstractValue as A
from arvon import Tensor as T
from arvon.tracing import current_transform


class AutodiffTests(unittest.TestCase):
    def test_scalar_derivatives_and_composition(self):
        x = T(2.0)

        def cube(t):
            return t * t * t

        self.assertEqual(z.grad(cube)(x).item(), 12)
        self.assertEqual(z.grad(z.grad(cube))(x).item(), 12)
        self.assertEqual(z.grad(z.grad(z.grad(cube)))(x).item(), 6)
        self.assertEqual(z.jvp(z.grad(cube), (x,), (T(3.0),))[1].item(), 36)
        self.assertEqual(z.grad(lambda t: z.jvp(cube, (t,), (x,))[1])(x).item(), 24)
        self.assertEqual(z.grad(lambda t: 4 / t - 2 * t)(x).item(), -3)
        self.assertEqual(z.grad(lambda t: t.mean(0, True))(x).item(), 1)
        self.assertEqual(z.grad(lambda _: T(1.0))(T(float("nan"))).item(), 0)

    def test_argnums_trees_and_broadcast(self):
        params = {"w": T([1.0, 2.0]), "b": [T(1.0)]}
        x = T([[1.0, 0.0], [0.0, 2.0]])
        calls = []

        def loss(p, x, *, scale):
            calls.append(scale)
            return scale * z.mean_square(x @ p["w"] + p["b"][0])

        value, (dx, dp) = z.value_and_grad(loss, (-1, 0))(params, x, scale=2)
        self.assertEqual(calls, [2])
        self.assertEqual(value.item(), 29)
        self.assertEqual(dx.tolist(), [[4, 8], [10, 20]])
        self.assertEqual(dp["w"].tolist(), [4, 20])
        self.assertEqual(dp["b"][0].item(), 14)
        self.assertEqual(z.grad(loss)(params, x, scale=2)["w"].tolist(), [4, 20])

    def test_reusable_maps_and_independent_slots(self):
        x = T([2.0, 3.0])
        weight = T([3.0, 4.0])
        calls = []

        def f(a, b, unused):
            calls.append(1)
            y = a * b + weight * a
            return {"ys": [y, y], "s": a.sum(), "constant": T(5.0)}

        out, pull = z.vjp(f, x, x, x)
        _, push = z.linearize(f, x, x, x)
        self.assertEqual(out["ys"][0].tolist(), [10, 21])
        x.zero_()
        weight.zero_()
        for scale in (1.0, 2.0):
            u = T([scale, scale])
            dy = push(u, u, u)
            self.assertEqual(dy["ys"][0].tolist(), [7 * scale, 10 * scale])
            self.assertEqual(dy["constant"].item(), 0)
            da, db, dc = pull({"ys": [u, u], "s": T(scale), "constant": T(1.0)})
            self.assertEqual(da.tolist(), [11 * scale, 15 * scale])
            self.assertEqual(db.tolist(), [4 * scale, 6 * scale])
            self.assertEqual(dc.tolist(), [0, 0])
        self.assertEqual(calls, [1, 1])

    def check_adjoint(self, f, *xs):
        vs = tuple(x * 0.25 + 0.5 for x in xs)
        y, dy = z.jvp(f, xs, vs)
        out, pull = z.vjp(f, *xs)
        self.assertEqual(out.tolist(), y.tolist())
        seed = y / 3 + 1
        grads = pull(seed)
        self.assertEqual([g.shape for g in grads], [x.shape for x in xs])
        lhs = (dy * seed).sum().item()
        rhs = sum((g * v).sum().item() for g, v in zip(grads, vs, strict=True))
        self.assertAlmostEqual(lhs, rhs, places=9)

        def shifted(eps):
            return f(*(x + eps * v for x, v in zip(xs, vs, strict=True)))

        fd = (shifted(1e-5) - shifted(-1e-5)) / 2e-5
        self.assertLess((dy - fd).abs().max().item(), 1e-7)

    def test_matmul_promotions_and_batched_broadcast(self):
        a = T(range(1, 13), "float64").reshape(2, 2, 3)
        b = T(range(1, 7), "float64").reshape(3, 2)
        for x, y in (
            (a[0, 0], b[:, 0]),
            (a[0, 0], b),
            (a, b[:, 0]),
            (a[0, 0], a.transpose(1, 2)),
            (a, b),
            (a.unsqueeze(1), b.expand(3, 3, 2)),
        ):
            with self.subTest(x=x.shape, y=y.shape):
                self.check_adjoint(z.matmul, x, y)

    def test_views_reductions_and_elementwise(self):
        x = T(range(1, 25), "float64").reshape(2, 3, 4)
        b = T([[1.0], [2.0], [3.0]])
        self.check_adjoint(lambda a, b: ((a + b) / b).sqrt().log().exp(), x, b)
        self.check_adjoint(
            lambda a: a[::-1, None, ..., ::-2].permute(3, 0, 2, 1).flatten(1), x
        )
        self.check_adjoint(lambda a: a.sum_squares((0, -1), True) - a.mean([0, -1]), x)
        self.check_adjoint(lambda a: a.view(4, 6).T.reshape(2, 12).copy(), x)
        self.check_adjoint(lambda a: z.broadcast_to(a, (2, 3, 4)).transpose(0, 2), b)
        self.assertEqual(z.grad(lambda v: v[0, 1, 2])(x).sum().item(), 1)
        self.assertEqual(z.grad(lambda v: v[:0].sum())(x).sum().item(), 0)
        self.assertEqual(
            z.grad(lambda v: v[1].sum_squares())(x)[1].tolist(), (x[1] * 2).tolist()
        )

    def test_vmap_shape_and_nested_indexing(self):
        x = T(range(1, 7), "float32").reshape(2, 3)

        def f(row):
            return row[::-1].sum_squares() + row[0]

        expected = [[3, 4, 6], [9, 10, 12]]
        self.assertEqual(z.vmap(z.grad(f), chunk_size=1)(x).tolist(), expected)
        self.assertEqual(
            z.grad(lambda a: z.vmap(f, chunk_size=1)(a).sum())(x).tolist(), expected
        )
        self.assertEqual(
            z.eval_shape(z.vmap(z.grad(f)), A.from_value(x)), A.from_value(x)
        )
        self.assertEqual(z.grad(lambda a: z.grad(f)(a).sum())(x[0]).tolist(), [2, 2, 2])
        self.assertEqual(
            z.grad(lambda a: z.vmap(lambda v: v.expand(2, 3))(a).sum())(x).tolist(),
            [[2] * 3] * 2,
        )
        self.assertEqual(
            z.grad(lambda a: z.vmap(z.matmul)(a, a).sum())(x).tolist(), (x * 2).tolist()
        )

    def test_abstract_derivatives_with_captured_seeds(self):
        seed = T([1.0, 2.0])
        spec = A.from_value(seed)
        self.assertEqual(
            z.eval_shape(lambda x: z.jvp(z.square, (x,), (seed,))[1], spec), spec
        )
        self.assertEqual(
            z.eval_shape(lambda x: z.vjp(z.square, x)[1](seed), spec), (spec,)
        )
        self.assertEqual(z.eval_shape(z.grad(lambda x: seed.sum()), spec), spec)

    def test_saved_matmul_precision(self):
        x = T([[1.0, 2.0], [3.0, 4.0]], "float32")
        with z.autocast("bfloat16"):
            y, push = z.linearize(z.matmul, x, x)
            _, pull = z.vjp(z.matmul, x, x)
        self.assertEqual(push(x, x).dtype, y.dtype)
        self.assertEqual(push(x, x).tolist(), (2 * y).tolist())
        self.assertEqual(pull(y)[0].dtype, x.dtype)
        _, push = z.linearize(z.matmul, x, x)
        with z.autocast("float16"):
            self.assertEqual(push(x, x).dtype, x.dtype)

    def test_mixed_precision(self):
        x = T([1.0, 2.0], "float32")
        y = T(2.0, "float64")
        dx, dy = z.grad(lambda a, b: (a.astype("float64") * b).sum(), (0, 1))(x, y)
        self.assertEqual((dx.dtype, dy.dtype), ("float32", "float64"))
        self.assertEqual((dx.tolist(), dy.item()), ([2, 2], 3))
        self.assertEqual(z.jvp(lambda a: a + y, (x,), (x,))[1].dtype, "float64")

    def test_custom_jvp_also_defines_reverse_mode(self):
        @z.custom_op("ad::cube")
        def cube(x):
            return x * x * x

        self.addCleanup(z.unregister, cube)
        cube.register_meta(lambda x: x)
        x = T(2.0)
        with self.assertRaisesRegex(NotImplementedError, "jvp"):
            z.grad(cube)(x)

        @cube.register_jvp
        def cube_jvp(xs, ts):
            return cube(*xs), 3 * xs[0] * xs[0] * ts[0]

        self.assertEqual(z.grad(cube)(x).item(), 12)
        self.assertEqual(z.grad(z.grad(cube))(x).item(), 12)
        self.assertEqual(z.jvp(cube, (x,), (x,))[1].item(), 24)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            z.register_rule(cube, "jvp", cube_jvp)

    def test_nonlinear_custom_tangent_is_rejected(self):
        @z.custom_op("ad::bad")
        def bad(x):
            return x.copy()

        self.addCleanup(z.unregister, bad)
        bad.register_meta(lambda x: x)
        bad.register_jvp(lambda xs, ts: (xs[0], ts[0] * ts[0]))
        with self.assertRaisesRegex(TypeError, "not linear"):
            z.grad(bad)(T(1.0))

    def test_validation_and_scope(self):
        x = T([1.0, 2.0])
        with self.assertRaisesRegex(TypeError, "scalar"):
            z.grad(z.square)(x)
        for v in (T([1, 2]), T([1j, 2j]), 1.0):
            with self.assertRaisesRegex(TypeError, "floating"):
                z.grad(z.sum)(v)
        for bad in ((T(1.0),), (x.astype("float32"),), (x, x)):
            with self.assertRaises(ValueError):
                z.jvp(z.square, (x,), bad)
        for argnums in (1, (), (0, -1)):
            with self.assertRaises(ValueError):
                z.grad(z.sum, argnums)(x)
        for op in (z.abs, z.min, z.max, lambda a: a // 2):
            with self.assertRaisesRegex(NotImplementedError, "jvp"):
                z.vjp(op, x)
        with self.assertRaises(TypeError):
            z.grad(lambda v: z.add(v, 1, out=x).sum())(x)
        with self.assertRaises(TypeError):
            z.grad(lambda v: v.view("uint32").sum())(x)
        _, pull = z.vjp(z.square, x)
        with self.assertRaises(ValueError):
            pull(T(1.0))
        self.assertIsNone(current_transform())
        self.assertEqual(pull(x)[0].tolist(), [2, 8])

    @unittest.skipUnless(z.cuda_available(), "requires CUDA")
    def test_cuda_device(self):
        x = T([1.0, 2.0, 3.0], "float32").cuda()
        dx = z.grad(lambda v: v[::-1].sum_squares() + v[0])(x)
        self.assertEqual(dx.device, x.device)
        self.assertEqual(dx.tolist(), [3, 4, 6])
        with self.assertRaisesRegex(ValueError, "device"):
            z.jvp(z.square, (x,), (x.cpu(),))
