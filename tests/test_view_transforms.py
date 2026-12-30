"""Logical view operations and primitive decompositions across transforms."""

import unittest

import arvon as z
from arvon import AbstractValue as A
from arvon import Tensor as T


class ViewTests(unittest.TestCase):
    def test_shape_uses_tensor_view_semantics(self):
        x = T(range(24), "float32").reshape(2, 3, 4)
        for fn in (
            lambda v: v[1, None, ..., ::-2],
            lambda v: v[..., -1].transpose(0, 1),
            lambda v: v[0:0].flatten(1, 2),
            lambda v: v[1].permute(-1, 0).reshape(2, -1),
            lambda v: v.view((6, 4)).view(dtype="uint16"),
            lambda v: v.unsqueeze(-2).expand(-1, -1, 5, -1).flatten(-2),
            lambda v: v.squeeze(0).T,
            lambda v: v.broadcast_to((4, 2, 3, 4)),
        ):
            with self.subTest(fn=fn):
                self.assertEqual(z.eval_shape(fn, x), A.from_value(fn(x)))
        self.assertEqual(z.eval_shape(lambda v: v[0, 1, -1], x), A((), "float32"))
        self.assertEqual(
            z.eval_shape(lambda v: v.flatten(), A((), "int32")), A((1,), "int32")
        )

    def test_indexing_and_view_errors(self):
        x = T(range(12)).reshape(3, 4)
        for fn, error in (
            (lambda v: v[..., ...], IndexError),
            (lambda v: v[:, 4], IndexError),
            (lambda v: v[:, ::0], ValueError),
            (lambda v: v.view(3, 5), ValueError),
            (lambda v: v.T.view(-1), ValueError),
            (lambda v: v.flatten(1, 0), ValueError),
            (lambda v: v.permute(1, 1), ValueError),
            (lambda v: v.expand(-1, -1, -1), ValueError),
        ):
            with self.subTest(fn=fn):
                with self.assertRaises(error):
                    fn(x)
                with self.assertRaises(error):
                    z.eval_shape(fn, x)
                with self.assertRaises(error):
                    z.batch(fn)(x.expand(0, 3, 4))

    def test_nested_mapping_preserves_hidden_axes_and_offsets(self):
        x = T(range(48), "float32").reshape(2, 2, 3, 4)
        fn = z.batch(z.batch(lambda a: a[..., ::-2].T.flatten()))
        result = fn(x)
        self.assertEqual(result.shape, (2, 2, 6))
        self.assertEqual(result[1, 1].tolist(), [39, 43, 47, 37, 41, 45])
        self.assertEqual(z.eval_shape(fn, x), A.from_value(result))
        self.assertEqual(
            z.batch(z.batch(lambda a: a[-1, 2]))(x).tolist(), [[10, 22], [34, 46]]
        )
        self.assertEqual(z.batch(lambda a: a.view(2, -1))(x[:0]).shape, (0, 2, 12))
        self.assertEqual(z.batch(lambda a: a.view("uint16"))(x).shape, (2, 2, 3, 8))

    def test_high_rank_empty_and_readonly_views(self):
        x = T(range(6)).view((1,) * 12 + (2, 3))
        fn = z.batch(lambda a: a.squeeze().unsqueeze(1).expand(-1, 4, -1))
        result = fn(x)
        self.assertEqual(result.shape, (1, 2, 4, 3))
        self.assertFalse(result.writable)
        self.assertEqual(z.eval_shape(fn, x), A.from_value(result))
        with self.assertRaises(ValueError):
            z.eval_shape(z.batch(lambda a: a.unsqueeze(0)), A((1,) * 32, "float32"))


class CompositeTests(unittest.TestCase):
    def test_generated_slots(self):
        x = T([2.0, 4.0])
        for fn in (
            lambda a: -abs(a),
            lambda a: 12 / a,
            lambda a: 13 // a,
            lambda a: 3 - a,
            lambda a: 4 * a,
            lambda a: 1 + a,
        ):
            self.assertEqual(z.eval_shape(fn, x), A.from_value(fn(x)))
            self.assertEqual(z.batch(fn)(x).tolist(), fn(x).tolist())
        self.assertEqual(z.primitives["neg"].arity, 1)
        self.assertEqual(z.primitives["matmul"].slot, "matrix_multiply")

    def test_decomposition_uses_existing_rules(self):
        @z.composite
        def error(x, y, *, dim=-1):
            return z.mean_square(x - y, dim=dim)

        x = T([[1.0, 2.0], [3.0, 4.0]])
        y = T([1.0, 1.0])
        self.assertIsInstance(error, z.Composite)
        self.assertEqual(error(x, y).tolist(), [0.5, 6.5])
        self.assertEqual(error.abstract_eval(x, y, dim=0), A((2,), "float64"))
        self.assertEqual(z.batch(error, (0, None))(x, y).tolist(), [0.5, 6.5])
        self.assertNotIn("error", z.custom_primitives)
        self.assertNotIn("square", z.primitives)
