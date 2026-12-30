"""Trace levels, redispatch and composable primitive rules."""

import unittest

import arvon as z
from arvon import Tensor as T
from arvon.tracing import current_transform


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
